// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

namespace TensorSharp.Graph
{
    /// <summary>
    /// The tuning a family measured for its <see cref="GraphProgram.WideTokenProducts"/> programs, by name and nothing else:
    /// no row thresholds, weight formats, libraries or kernels (D07). The IR states what a program computes; how a backend
    /// serves it at that width is the backend's lowering policy, which maps the profile to the backend's own routes where
    /// the family registered them with it (the GGML backend's <c>GgmlWideTokenLowering</c>). A backend with no policy for
    /// the profile, and a program without one, take the backend's defaults.
    /// </summary>
    public sealed record GraphWideTokenProfile
    {
        public GraphWideTokenProfile(string name)
        {
            if (string.IsNullOrWhiteSpace(name)) throw new ArgumentException("A wide-token profile has a name.", nameof(name));
            Name = name;
            Key = StableKey(name);
        }

        /// <summary>The profile's name, as the family and a backend's policy know it.</summary>
        public string Name { get; }

        /// <summary>The profile's part of a program's signature: FNV-1a over the name's UTF-16 code units, the same in every
        /// process and run (unlike <see cref="string.GetHashCode()"/>), so a signature stays deterministic.</summary>
        public long Key { get; }

        private static long StableKey(string name)
        {
            ulong h = 14695981039346656037UL;
            foreach (char c in name)
            {
                h ^= c;
                h *= 1099511628211UL;
            }
            return unchecked((long)h);
        }
    }

    /// <summary>
    /// A tensor-parallel group's sum for the tensor executors, whose ranks' plans run in lockstep on one thread
    /// (TensorGraphExecutor.RunRanked): each rank's <see cref="GraphOp.AllReduce"/> hands its partial in, and the last rank's
    /// arrival sums them in place (the group's collective) before any rank runs its next op.
    /// </summary>
    public interface IGraphCollective
    {
        int Degree { get; }
        /// <summary>Rank <paramref name="rank"/>'s partial (a reference the collective releases once it summed).</summary>
        void Contribute(int rank, Tensor partial);
    }

    /// <summary>How a leaf's bytes are bound.</summary>
    public enum GraphLeafRole
    {
        /// <summary>Read-only model bytes (a weight, a family constant), resident on the device.</summary>
        Weight = 0,
        /// <summary>Read-write bytes the program updates in place (KV caches, recurrent states).</summary>
        State = 1,
        /// <summary>Per-run values (activations, positions, masks, write indices).</summary>
        Input = 2,
        /// <summary>State scratch. This program writes every byte that its consumers will read, including reads by later programs.</summary>
        OverwrittenState = 3,
    }

    /// <summary>Element formats of leaves: GGUF's tensor type ids (the formats weights arrive in).</summary>
    public static class GraphFormat
    {
        public const int F32 = 0, F16 = 1, Q4_0 = 2, Q8_0 = 8, Q5_K = 13, Q6_K = 14, IQ4_NL = 20, I32 = 26, I64 = 27, BF16 = 30;
    }

    /// <summary>
    /// <see cref="GraphOp.FlashAttnExt"/>'s ip[2]: what its query rows are, as the model that emitted them says. The op's ip:
    /// [0] ggml's accumulation precision, [1] the most keys a mask row leaves finite (0: unknown), [2] one of these, and
    /// [3] a sliding window's band where the executor reads band masks on the device
    /// (<see cref="GraphCapabilities.BandMasksOnDevice"/>; such an op's [2] is <see cref="Unsaid"/>: its rows are decode rows or
    /// a verify window). An op that is neither marked nor banded carries at most two ip, so its program keeps the bytes and
    /// signature it had.
    /// </summary>
    /// <summary>The accumulation precision a <see cref="GraphOp.FlashAttnExt"/> op asks for (its ip[0]).</summary>
    public static class GraphAttentionPrecision
    {
        /// <summary>ggml's GGML_PREC_F32: the products accumulate in F32 (the operands may be rounded on the way, as ggml-cuda's
        /// flash attention takes F16 queries and probabilities).</summary>
        public const long F32Accumulation = 10;

        /// <summary>Every product of the attention in F32, operands included (TensorSharp's own value, outside ggml's): where
        /// the executor has such an attention it runs it (ggml_cuda: TensorSharp's F32 attention, the legacy DeepSeek V4.1
        /// engine's), elsewhere it is <see cref="F32Accumulation"/>. For a model whose outputs are step functions of the
        /// attention (DeepSeek V4.1's quantized caches).</summary>
        public const long ExactF32 = 11;

        /// <summary>F16 operands, F32 scores, softmax and output, on tensor cores (TensorSharp's own value, outside ggml's):
        /// ggml_cuda runs TensorSharp's tensor-core vision attention (sm_80+, an unmasked attention of 64- or 72-wide heads
        /// without grouped heads), where ggml-cuda's only flash-attention kernel for 72-wide heads accumulates in F16;
        /// elsewhere it is <see cref="F32Accumulation"/>. For a vision tower's bidirectional attention.</summary>
        public const long TensorCores = 12;
    }

    /// <summary>A weight product's <see cref="GraphOp.MulMat"/> accumulation precision (ip[0]) beyond ggml's (0: its default,
    /// 10: GGML_PREC_F32).</summary>
    public static class GraphProductPrecision
    {
        /// <summary>A float weight's (F32, F16, BF16) product over F32 columns, every column reduced in one fixed order whatever the
        /// columns beside it, all in F32 (TensorSharp's own value, outside ggml's): a request's row then computes what it computes
        /// alone, at any step width. ggml_cuda runs TensorSharp's kernel (the weights read once a tile of columns); the other GGML
        /// backends each column as its own mat-vec. For the families whose float projections must not round by the step's row
        /// count (StandardDecoderModel.ExactFloatRowProducts).</summary>
        public const long ExactRows = 11;

        /// <summary>As a product's source precision (<see cref="GraphOpParams.MulMat.Ip.SrcPrecision"/>, TensorSharp's value beside
        /// ggml's GGML_PREC_F32): its operands may be rounded to IEEE half, the result accumulated in F32. ggml_cuda runs an F16
        /// weight's product so on TensorSharp's tensor-core linear; a tensor executor may take an F32 weight's product on half
        /// operands (direct CUDA: cuBLAS's 32F_FAST_16F, no conversion pass over the activations).</summary>
        public const long F16Operands = 20;

        /// <summary>As a product's source precision: ggml's GGML_PREC_F32, every operand kept in F32. ggml-metal runs its F32 matrix
        /// kernels; a tensor executor whose GEMM rounds F32 operands (MLX on M5's TF32 path) takes a product that does not
        /// (<see cref="TensorGraphExecutor.ProductOperandsF32Requested"/>).</summary>
        public const long F32Operands = 10;

        /// <summary>As a product's source precision (TensorSharp's value, outside ggml's): where the executor's F32 GEMM truncates
        /// its operands to TF32 (MLX on M5's NAX path), the F32 input is rounded to its nearest TF32 value first, one pass over
        /// it: the product's error without the truncation's bias toward zero. Elsewhere the executor's usual product. Only the
        /// tensor executors read it (a GGML program does not carry it).</summary>
        public const long NearestTf32Operands = 30;
    }

    public static class GraphAttentionRows
    {
        /// <summary>Not said (decode rows, a verify window, a drafter's rows): an executor keeps the arithmetic decode rows
        /// share.</summary>
        public const long Unsaid = 0;

        /// <summary>One sequence's prompt chunk: prompt tokens a plain and a speculating request forward through the same
        /// chunks, never a verify window's or a drafter's rows. An executor may attend them with arithmetic decode rows do not
        /// share (the CUDA executor's 8-bit prompt attention).</summary>
        public const long PromptChunk = 1;
    }

    /// <summary>
    /// How the one-row steps of a row-invariant step's window (<see cref="GraphProgram.RowSteps"/>) read their keys
    /// (FlashAttnExt's RowBucket and RowBand ip): the window attends cache cells [first, end) for all of its rows, where a
    /// one-row step at position p attends [first(p), end(p)): end(p) the bucket of <see cref="Bucket"/> cells at or above
    /// p + 1 (the window's end where that is lower), first(p) 0, or with a sliding window of <see cref="Band"/> cells the bucket
    /// at or below p - band (0 while p &lt;= band); first is a multiple of <see cref="Bucket"/>. An executor whose attention
    /// arithmetic follows the keys it reads (ggml-cuda's key splits) attends each row over its one-row step's keys, which a
    /// row finds from its mask (its last finite key is p). Default (0, 0): every row's one-row step reads the window's keys.
    /// </summary>
    public readonly record struct AttentionRowViews(int Bucket, int Band);

    /// <summary>A weight held in a quantized block layout (GGUF's formats): what a backend needs to
    /// run a product with it (its resident copy is found by <see cref="CacheKey"/>).</summary>
    public interface IGraphWeight
    {
        int Format { get; }
        /// <summary>Extents innermost first: input width, output rows, and (stacked experts) the expert count.</summary>
        long Ne0 { get; }
        long Ne1 { get; }
        long Ne2 { get; }
        /// <summary>The raw blocks (host memory; may be released once a backend made them resident).</summary>
        IntPtr Data { get; }
        /// <summary>The key a backend's resident copy is registered under.</summary>
        IntPtr CacheKey { get; }
        long Bytes { get; }

        /// <summary>An F32 weight whose products keep exact F32 arithmetic on every backend (no TF32, no half operands): a LoRA
        /// factor, whose small updates the narrowed products would lose. An executor's direct products
        /// (<c>TensorGraphExecutor.DirectProducts</c>) honor it.</summary>
        bool ExactProducts => false;
    }

    /// <summary>Stacked experts (<see cref="IGraphWeight.Ne2"/> of them) whose members a backend can
    /// also take one at a time (each with its own resident copy).</summary>
    public interface IGraphExpertWeights : IGraphWeight
    {
        IGraphWeight Expert(int index);
    }

    public enum GraphNodeKind : byte { Leaf, Op, Effect, Output, Alias, Boundary, Fused, FusedEnd }

    /// <summary>
    /// What a fused region computes (see <see cref="GraphProgramBuilder.BeginFused"/>). The region's ops are
    /// the reference: an executor with a kernel for the kind may compute the region's results from its
    /// inputs in one dispatch; any other runs the ops.
    /// </summary>
    public enum GraphFusion
    {
        /// <summary>A gated delta rule's inputs for one sequence. Inputs: the conv window [convRows, channels]
        /// (time innermost), qkv [channels, rows], the conv kernel [width, channels], alpha and beta
        /// [vHeads, rows], dt and a [vHeads]. Ip: dk, kHeads, dv, vHeads. Fp: the L2 norm's eps. Results:
        /// the conv input [convRows + rows, channels] (window then rows, time innermost); q and k
        /// [dk, heads, rows, 1], each head L2-normed (x / sqrt(sum x^2 + eps)), of silu(ssm_conv); v
        /// [dv, vHeads, rows, 1] of silu(ssm_conv); g = softplus(alpha + dt) * a and beta = sigmoid(beta),
        /// both [1, vHeads, rows, 1].</summary>
        DeltaNetPrep = 1,
        /// <summary>rms_norm(y) * w * silu(z) per head (sigmoid(z) with Ip[0] = 1). Inputs: y and z [d, heads, rows],
        /// w [d]. Fp: eps. Result: [d, heads, rows].</summary>
        GatedRmsNorm = 2,
        /// <summary>A SwiGLU feed-forward: down · (silu(gate · x) * (up · x)). Inputs: x [n, rows], then the
        /// weights: gate_up (gate rows then up rows) and down, or (Ip[0] = 1) gate, up and down. With Ip[1] = 1 the
        /// projections have biases, which follow the weights in the same order (gate_up's [2 ff] and down's [n], or
        /// gate's, up's and down's): down · (silu(gate · x + b_gate) * (up · x + b_up)) + b_down. Result: [n, rows].</summary>
        SwigluFfn = 3,
        /// <summary>The routed experts of a softmax-gated MoE layer: the top-K experts of each row by its router
        /// logits, their softmax weights renormalized over the K (Ip[1] = 1) or as they are (Ip[1] = 0), and the
        /// weighted sum of their SwiGLU feed-forwards. Inputs: x [n, rows], the router logits [E, rows], then the
        /// stacked experts gate, up and down. Ip: K, renormalize. Result: [n, rows].</summary>
        RoutedExperts = 4,
        /// <summary>A gated delta-net layer's mixer over one sequence's prompt chunk, from its input projections to the
        /// gated output: the inputs' prep (holding a <see cref="DeltaNetPrep"/> region), the recurrence, the conv window
        /// and recurrent state updates (effects inside the region) and the gated norm (a <see cref="GatedRmsNorm"/>
        /// region). Inputs: qkv [channels, rows], z [dv * vHeads, rows], alpha and beta [vHeads, rows], the conv kernel
        /// [width, channels], dt and a [vHeads], the norm weight [dv], the conv window [width - 1, channels] and the
        /// recurrent state [dk, dv, vHeads, 1] (both written in place). Ip: dk, kHeads, dv, vHeads, the output gate
        /// (0 silu, 1 sigmoid), the conv width. Fp: eps. Result: the gated output [dv, vHeads, rows].</summary>
        DeltaNetPrompt = 5,
        /// <summary>A hyper-connection read: each of the hc residual streams RMS-normed and the row scaled by the gammas
        /// (xn), the low-rank gate sigmoid(up · silu(down · xn / hc)), the streams' gated mean and the injection
        /// weights inject · xn. Inputs: the streams [hc * n, rows], the gammas [hc * n], then the down [hc * n, lr],
        /// inject [hc * n, hc] and up [lr, hc * n] weights (no per-tensor scale). Ip: n, hc, lr, optionally 1 for
        /// single-token decode lanes. Fp: eps. Results: the mix [n, rows] and injection weights [hc, rows].</summary>
        HcRead = 6,
        /// <summary>A prompt chunk's hyper-connection scatter: the residual streams plus the block output in every stream,
        /// weighted by 2 * sigmoid(inject / hc). Inputs: the residual streams [hc * n, rows], the block output [n, rows]
        /// and the read's injection weights [hc, rows]. Optional next-read inputs: gamma [hc * n] for a prepared
        /// <see cref="HcNorm"/>, or gamma and projection [hc * n, hc] for a prepared decode read, with Fp eps.
        /// Ip: n, hc. Result: the residual streams [hc * n, rows].</summary>
        HcScatter = 7,
        /// <summary>A prompt chunk's hyper-connection mix: the streams' mean of the normed rows gated by sigmoid of their
        /// gates. Inputs: the normed streams and the gates before their sigmoid, both [hc * n, rows]. Ip: n, hc. Result:
        /// the mix [n, rows].</summary>
        HcMix = 8,
        /// <summary>Ops that read only the region's inputs and whose results are read later (a shared expert beside the
        /// router and the routed experts): an executor may run them beside the step's other work (a second stream), and
        /// waits for them where their results are first read. Inputs: what the region reads. Results: what it computes.
        /// Executors that do not run it so compute the ops in place.</summary>
        ConcurrentBranch = 9,
        /// <summary>A router's selection: each row's top-K experts by their softmax probabilities (a tie to the lower
        /// expert) and their weights - the probabilities, renormalized over the K (Ip[1] = 1) or as they are. Inputs: the
        /// router logits [E, rows]. Ip: K, renormalize; another router than that carries <see cref="GraphMoeRoutingParams"/>'
        /// too. Results: the ids [K, rows] (I32) and the weights [1, K, rows].</summary>
        MoeSelect = 10,
        /// <summary>A gated attention output: attn * sigmoid(gate). Inputs: attn [d * heads, rows] and gate [d, heads, rows] (a
        /// view of the query projection, its heads interleaved with the queries). Result: [d * heads, rows].</summary>
        SigmoidGate = 11,
        /// <summary>A MoE layer's output plus its shared expert gated per row: moe + shared * sigmoid(x . w). Inputs: moe and
        /// shared [n, rows], x [n, rows] (the layer's input) and w [n] (ffn_gate_inp_shexp). Result: [n, rows].</summary>
        SharedExpertGate = 12,
        /// <summary>A sparse attention layer's block selection and its attention, for one sequence over its cache window (Qwen
        /// 3.8's QSA past its dense budget): the selection's ops (the pooled keys' gather, the lightning indexer, the top-k and
        /// the top-k mask) and the flash attention under that mask. Block b is cells b R .. b R + R - 1, visible to the row at
        /// KV index p iff b &lt; (p + 1) / R; its pooled key is the second half of its last member's row of the indexer cache.
        /// A row attends its <c>picks</c> best visible blocks whole (by score, a tie to the lower block; every visible block
        /// where there are no more) and its own incomplete tail block's cells up to p. Inputs: the rows' indexer queries
        /// [idxDim, idxHeads, rows] (rotated), the indexer cache [2 idxDim, capacity], the attention's queries [d, heads, rows],
        /// the K and V caches [d, capacity, kvHeads] and the rows' KV indices [rows] (the rows the step wrote). Ip: R, picks,
        /// the window (the keys the mask spans), idxDim, idxHeads, heads, kvHeads, d, the attention's key bound (its kvMax).
        /// In optional Ip[9], bit value 1 requests sparse prefill and bit value 4 requests indexed attention for one canonical row,
        /// whether it is a decode token or a prompt's final chunk and whether the graph replays.
        /// Bit value 2 opts into scoring the mapped pooled keys directly during indexed decode.
        /// Both use the canonical layout. Rows are absolute cache positions,
        /// block b maps in order to cells [b * ratio, (b + 1) * ratio), and the tail consists of the current
        /// incomplete block up to the query position. The mask is plain causal, K/V are cache prefixes, and
        /// the enclosed attention reads the region's query through permutation [0, 2, 1, 3].
        /// Fp: attention scale and indexer head weight. Result: attention [d, heads, rows].</summary>
        QsaAttention = 13,
        /// <summary>A sparse attention layer's indexer keys for one sequence's rows (Qwen 3.8's QSA): each row's raw key into
        /// its [raw | pooled] row of the indexer cache (the pooled half 0 times the raw key), and every block the rows complete
        /// pooled into its last member's row - the mean of its members' raw keys as the cache holds them, RMS-normed with the
        /// norm weight and rotated at its first cell's position. The writes are effects inside the region. The ops also pool
        /// again blocks complete before the step (a short chunk's last ones), to the values they hold; a kernel need not.
        /// Inputs: the rows' raw keys [d, rows], the indexer cache [2 d, capacity], the rows' KV indices [rows] (consecutive),
        /// the norm weight [d] and the rotary positions [n] of the first cells of the blocks the ops pool: from the first
        /// block the rows complete, or (Ip[2] = 1, a short chunk) the last n blocks complete once they are written. Ip: d, R, the
        /// short chunk flag, the rotary dims, mode and original context. Fp: the norm's eps, 1 / R, the rotary's base,
        /// frequency scale, extrapolation factor, attention factor, beta fast and beta slow. Result: the pooled write.</summary>
        QsaKeys = 14,
        /// <summary>A verify window's commit over the gated delta-net layers of one program (a pipeline stage's, a rank's):
        /// each layer's recurrent state after the window's first <c>kept</c> rows and its conv window after them. Inputs, five a
        /// layer: the state source, the state target, the window's saved scan inputs (q and k [saved rows, kHeads, S], v
        /// [saved rows, vHeads, S], the gates and the betas [saved rows, vHeads], each a region of its own), the conv history
        /// [convRows + capacity, channels] and the conv window [convRows, channels]. Ip: S (the key and value head width), vHeads,
        /// kHeads, the saved rows, convRows, channels, the history's pitch (floats a channel), kept, then three a layer: the rows
        /// to step, the source's and the target's offsets (floats). A layer with rows to step takes the gated delta rule over the
        /// first of them in its saved inputs from the source's state (on the decode rows' kernels: the window's rounding), the
        /// rows' outputs and the state after them written at the target's offset ([outputs | state]); with none, the source's
        /// state at the target's offset; with -1, its state stays. Every layer's conv window takes the history's columns
        /// [kept, kept + convRows) of each channel. The writes are effects and aliases inside the region. Result: the last
        /// layer's conv window write.</summary>
        DeltaNetCommit = 15,
        /// <summary>An attention layer's query and key prep and its cache writes for one sequence's rows: each query head of q
        /// and KV head of k RMS-normed with its weight (x * rsqrt(mean(x^2) + eps), then times the weight) and rotated at the row's
        /// position (ggml_rope_ext, single-axis); the rotated keys and the values written into the K and V caches at the rows' KV
        /// indices, rounded to the caches' type. The writes are effects inside the region. Inputs: q [d, heads, rows] and k
        /// [d, kvHeads, rows] (views of the projections, d contiguous: before the copies and norms the ops run), v
        /// [dv, kvHeads, rows], the q and k norm weights [d], the K and V caches [d, capacity, kvHeads] and [dv, capacity, kvHeads],
        /// the rows' rotary positions [rows] (I32) and their KV indices [rows]. Ip: heads, kvHeads, d, dv, the rotary dims, mode and
        /// original context, then (optional) 1 where only the attention reads the result, through its [d, rows, heads] permute (an
        /// executor may then lay it out head by head). Fp: the norms' eps, the rotary's base, frequency scale, extrapolation factor,
        /// attention factor, beta fast and beta slow. Result: the rotated queries [d, heads, rows].</summary>
        AttentionPrep = 16,
        /// <summary>DFlash2's grouped dynamic convolution of a block's rows: out[r][c] = sum over taps t &lt;= r of
        /// x[r - t][c] * base[side][t][c] + x[r - t][c] * taps[r][side * width * groups + t * groups + c / group], each product
        /// rounded on its own, each tap's two products added, and the taps added in order (tap 0's term, then the result plus
        /// each later tap's: zero on the rows before that tap reaches). Inputs: x [hidden, rows], taps [stride, rows] (the
        /// conv projection of the sublayer's input) and the base kernel [hidden, width, 2]. Ip: width, group, groups, side,
        /// stride, then (optional) a block's rows: the rows are blocks of that many one after another (several requests'
        /// blocks), each convolved on its own (r counts from its block's first row). Result: [hidden, rows].</summary>
        DFlashConv = 17,
        /// <summary>A diffusion transformer's adaLN modulation of a packed sequence: each row RMS-normed and times the norm
        /// weight, then n + n * scale + shift, where scale and shift are columns of the modulation matrix picked by the row's
        /// segment. Inputs: x [hidden, rows] (F32, rows contiguous), the norm weight [hidden], mods [hidden, columns] (F32,
        /// contiguous: column c is one modulation vector) and the segment table [3, segments] (I32: start, end, column base
        /// of each run of rows, sorted, contiguous and covering [0, rows); an input fixed for a request). Ip: the shift and
        /// scale offsets from a segment's column base. Fp: eps. Result: [hidden, rows]. The ops (<see
        /// cref="GraphDitRegions.AdaLnModulate"/>) norm the whole sequence once, then modulate and concatenate it segment
        /// by segment.</summary>
        AdaLnModulate = 18,
        /// <summary>A diffusion transformer's gated residual over a packed sequence: base + (delta + (mm + bias)) * gate,
        /// the gate a column of the modulation matrix picked by the row's segment. Inputs: base and mm [hidden, rows] (F32,
        /// rows contiguous; mm a projection's product), then the bias [hidden] (Ip[1] = 1) and the delta [hidden, rows] (Ip[2]
        /// = 1, a LoRA update the projection's kernel did not take), mods [hidden, columns] and the segment table [3,
        /// segments] (as <see cref="AdaLnModulate"/>'s). Ip: the gate's offset from a segment's column base, bias, delta.
        /// Result: [hidden, rows].</summary>
        GatedResidual = 19,
        /// <summary>Attention's q/k prep with a rotary table: each head of q and k RMS-normed (times its weight where Ip[1]
        /// says so), then x * cos + rotate_half(x) * sinSigned over its first rot dims, the rest passed through. The table
        /// holds a row's angles for the two halves of the rotated dims (any positions: fractional, several axes) and the
        /// sine's sign is on the table: sinSigned = [-sin(first half), sin(second half)], so the half-swapped head [x2, x1]
        /// times it is rotate_half(x) * sin. Inputs: q and k [D, heads, rows] (F32, D contiguous; views of a projection),
        /// then q's and k's norm weights [D] (as Ip[1]'s bits 0 and 1 say), cos and sinSigned [rot, rows], and with Ip[2] = 1
        /// v [D, heads, rows]. Ip: rot (even, at most D), norm weights (bit 0 q, bit 1 k), attend. Fp: eps, then with
        /// attend the attention's scale and V's power-of-two scale. Results: the rotated q and k [D, heads, rows]; with
        /// attend the region goes on through the unmasked attention that reads them (a nested <see cref="DitAttention"/>
        /// region), and its result is that attention [D * heads, rows]: softmax(scale q k^T) v per head with K and V at F16, V
        /// divided by its scale before and the result multiplied by it after (<see cref="GraphDitRegions.TableRopeQkNorm"/>).</summary>
        TableRopeQkNorm = 20,
        /// <summary>A projection with unmerged low-rank updates: w · x plus up_i · (down_i · x) on the rows of each part's slot.
        /// Inputs: x [in, rows] (F32), the weight w [in, out], then each part's down [in, rank] and up [rank, slot rows]
        /// (F16 or F32, the adapter's scale folded into up), in slot order. Ip: the slots that carry a part (bit s: rows
        /// [s * slot rows, (s + 1) * slot rows) of the output, at most three slots), the slot rows (0: out, one slot). Result
        /// [out, rows] (no bias).</summary>
        LoraLinear = 21,
        /// <summary>A diffusion transformer's unmasked attention over a packed sequence: softmax(scale q k^T) v per head, with K
        /// and V at F16, V divided by its power-of-two scale before (the F16 accumulator's headroom) and the result multiplied
        /// by it after. Inputs: q, k and v [D, heads, rows] (F32, D contiguous, any head and row strides: views of a
        /// projection). Fp: scale, V's scale. Result: [D * heads, rows]. The ops (<see cref="GraphDitRegions.Attention"/>) are
        /// the flash path of MiniMax-H3's native graph; the GGML executor lowers the region to that graph's own nodes
        /// (ggml_h3_attention.h: on ggml-metal's tensor API the keys padded to 64 and the queries chunked, which the ops cannot
        /// say), and <see cref="TableRopeQkNorm"/>'s attend form holds it.</summary>
        DitAttention = 22,
        /// <summary>A ViT's self-attention over equal-length sequences packed along the rows (a batch of image tiles), from
        /// the block's normed input: qkv = w · x (+ b), each head's q, k and v interleaved (head h's three at rows [3D·h,
        /// 3D·(h+1)) of a qkv row); then per sequence q and k RMS-normed per head without a gain and rotated over their first
        /// rot dims by the tables [rot, seq] every sequence shares, and the unmasked attention per head (a nested <see
        /// cref="TableRopeQkNorm"/> attend form); the sequences' results concatenated. Inputs: x [dim, rows] (F32, rows =
        /// sequences · seq), w [dim, 3·dim], the bias [3·dim] where Ip[3] says, cos and sinSigned [rot, seq]. Ip: heads, rot,
        /// sequences, bias. Fp: eps, the attention's scale, V's power-of-two scale. Result: [dim, rows]. The ops (<see
        /// cref="GraphDitRegions.VitAttention"/>) are the unfused graph of MiniMax-H3's ViT decoder (h3_vit_decode); ggml_cuda
        /// serves it as that decoder's fused nodes: the product on cuBLAS F16 and one cuDNN attention over the whole batch,
        /// with the bias added in its prep.</summary>
        VitAttention = 23,
        /// <summary>A residual branch closed by its last projection, bias and per-channel layer scale: base + (W · act(x) + b)
        /// * scale. Ip[0] is the form: 0 a projection (inputs base [hidden, rows], x [in, rows], w [in, hidden], then b
        /// [hidden] and scale [hidden] as Ip[1] says; act is the identity); 1 a SwiGLU FFN (inputs base, x, the gate|up
        /// weight w1 [in, 2·ffn], its bias b1 [2·ffn], the down weight w2 [ffn, hidden], its bias b2 [hidden], then scale:
        /// act(x) = swiglu(w1 · x + b1), W = w2, b = b2). Ip[1]: bit 0 the biases, bit 1 the scale. Result: [hidden, rows].
        /// The ops (<see cref="GraphDitRegions.ScaledResidual"/>) are MiniMax-H3's ViT decoder's unfused residuals; ggml_cuda
        /// serves the F16 form as its fused ones (the products on cuBLAS F16, the SwiGLU and b1 in the down product's input,
        /// the bias and scale in H3_FUSED_SCALED_RESIDUAL).</summary>
        ScaledResidual = 24,
        /// <summary>Several sequences' verify-window recurrences of one gated delta-net layer (a batched verify: each sequence on
        /// its own state): the sequences' GatedDeltaNet ops, each the window form (its rows' outputs alone, its scan inputs
        /// saved, the state read and left). Inputs: per sequence its op's q, k, v, g, beta, state and saved-inputs leaf, in
        /// sequence order. Ip: the sequences, then each one's saved-input rows. Results: each sequence's op result, in order.
        /// An executor may run every sequence's scan in one dispatch; each sequence's values are its op's.</summary>
        DeltaNetScans = 25,
        /// <summary>Several block drafter lanes' attentions (several requests' blocks drafted in one program, each lane's rows
        /// over its own KV ring under its own mask): the lanes' FlashAttention ops and the concatenation of their results along
        /// the rows. Inputs: per lane its op's q, K, V and mask, in lane order. Ip: the lanes. Fp: the scale. Result: the lanes'
        /// attentions [d, heads, lanes * rows]. An executor may run every lane's in one dispatch; each lane's values are its op's.</summary>
        RingAttentionLanes = 26,
        /// <summary>Several sequences' attentions of one layer (a batched verify's windows, each over its own caches): the
        /// sequences' cache writes and attention ops, which read the region's inputs and each sequence's own caches alone.
        /// Inputs: the step's q, k and v, or just q when a preceding region wrote the caches. Results: each sequence's
        /// attention [heads * dv, its rows], in order. An executor may run
        /// the region's ops at its end and launch the sequences' attention kernels together (each sequence's values its ops');
        /// any other computes the ops in place.</summary>
        SequenceAttentions = 27,
        /// <summary>Several sequences' delta-rule inputs of one gated delta-net layer (a batched verify's windows, each sequence
        /// with its own conv window and history): each sequence's <see cref="DeltaNetPrep"/> region and the copy of its conv
        /// input into its conv history. Inputs: per sequence its conv window, qkv, alpha and beta (its prep region's), its conv
        /// history's view [convRows + rows, channels] and, with ip[5] set, its window's saved scan inputs (the leaf its
        /// GatedDeltaNet window op saves q | k | v | g | beta into), in sequence order; then the conv kernel, dt and a. Ip: dk,
        /// k heads, dv, v heads, the sequences, the saved-inputs flag. Fp: eps. Results: per sequence its prep's q, k, v, g and
        /// beta, in sequence order. An executor may run every sequence's prep in one dispatch, writing each conv input into its
        /// history (and its results into its saved inputs' planes, read there by the scans); each value is its op's.</summary>
        DeltaNetPreps = 28,
        /// <summary>Several sequences' gated norms of one gated delta-net layer (a batched verify's windows) and the concatenation
        /// of their results along the rows: each sequence's <see cref="GatedRmsNorm"/> region, then the concatenation. Inputs:
        /// per sequence its norm's y and z, in sequence order; then the norm weight. Ip: the sigmoid flag, the sequences. Fp:
        /// eps. Result: the concatenation [heads * d, every sequence's rows]. An executor may run every sequence's norm in one
        /// dispatch into the concatenation; each value is its op's.</summary>
        GatedRmsNorms = 29,
        /// <summary>Inkling 2's attention over one sequence's keys (Inkling2RuntimeModel): the keys a row sees found from the
        /// positions, each score's relative bias gathered from the row's table. Inputs: q [d, rows, heads], K [d, keys, kv]
        /// and V [dv, keys, kv] (F16 or F32), T [extent + 1, heads, rows] (B r - t by distance, the last entry - t) and the
        /// step's positions (I32). Ip: the ring's cells (0: a linear window), the extent, the band (0: none), the first
        /// key's position (a linear window), the attention floor, the rows' first index in the positions. Fp: the scale.
        /// Result: [dv, heads, rows]. The region's ops are a placeholder: a family emits it only for an executor that serves
        /// it (<see cref="GraphCapabilities.RelativeBiasAttention"/>), and one that cannot fails the build.</summary>
        InklingAttention = 30,
        /// <summary>Inkling 2's L2 clip: each [d] vector of x [d, heads, rows] (contiguous), after the optional per-channel
        /// scale w [d, heads] (Ip[0] = 1), times min(1, threshold / (||v|| + 1e-6)). Inputs: x[, w]. Ip: has the scale. Fp:
        /// threshold. Result: [d, heads, rows].</summary>
        InklingClip = 31,
        /// <summary>Inkling 2's causal short convolution of one sequence's rows with its residual: out = scale (x + conv), conv
        /// the static taps over [window | x] (ggml_ssm_conv's order: tap i of output t reads input t + i, the last tap the row
        /// itself) plus, with dynamic taps, each head's x[t - L] times the row's lag-L tap; the window then holds the last
        /// taps - 1 inputs. Inputs: x [channels, rows] (contiguous), the window [taps - 1, channels] (a view of the state leaf,
        /// written in place), the kernel [taps, channels][, the dynamic taps [taps * heads, rows]]. Ip: heads (0: none). Fp:
        /// scale. Result: [channels, rows].</summary>
        InklingConv = 32,
        /// <summary>Inkling 2's attention over depth: the states [hidden, n, rows] (a strided view of the stream) RMS-normed
        /// with no weight, scored against each query (the weight [hidden, queries]), softmax over the n states of the scores
        /// times Fp[1], and the normed states' mix [hidden, queries, rows]. Fp: eps, scale.</summary>
        InklingMix = 33,
        /// <summary>Inkling 2's loop controller: x - tanh(forget g) x + tanh(gain g) m, g = down [rms(x); rms(m)] (no norm
        /// weight). Inputs: x and m [hidden, rows] (contiguous), down [2 hidden, rank], gain and forget [rank, hidden] (F32).
        /// Fp: eps. Result: [hidden, rows].</summary>
        InklingControl = 34,
        /// <summary>Inkling 2's router: probs = sigmoid(logits [E, rows]), the top K of probs + bias (a tie to the lower
        /// expert) and their unbiased probs normalized (sum + 1e-20) and times Fp[0]. Inputs: logits, bias [E]. Ip: K. Results:
        /// the ids [K, rows] (I32) and the weights [1, K, rows].</summary>
        InklingRoute = 35,
        /// <summary>Inkling 2's SITU over a fused gate|up product [2 ff, K, rows] (gate the first ff rows):
        /// beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb). Fp: beta, lb. Result: [ff, K, rows].</summary>
        InklingSitu = 36,
        /// <summary>Inkling 2's routed experts' weighted sum: sum_k down[:, k] * weights[k] for each row, the products rounded
        /// and added in expert order. Inputs: down [hidden, K, rows] (contiguous), weights [1, K, rows]. Result: [hidden, rows].</summary>
        InklingExpertSum = 37,
        /// <summary>Inkling 2's routed experts' products for a few rows, as MulMatId: experts [K, M, E] (quantized), x
        /// [K, 1 or used, rows] (F32), ids [used, rows] (I32) -> [M, used, rows]. Served where the kernel takes the weight
        /// type and the rows (each expert the rows picked read once for all of its pairs); otherwise its MulMatId runs.</summary>
        InklingExperts = 38,
        /// <summary>Several sequences' short convolutions at once: x [channels, rows] (the step's rows), kernel [taps,
        /// channels][, dynamic taps [taps * heads, rows]], then per sequence its window leaf [taps - 1, conv channels] (and,
        /// in a verify, its history leaf). Ip: heads (0: none), verify (1), sequences, the channels' offset in the leaves,
        /// taps - 1, each sequence's rows. Fp: scale. Result: [channels, rows].</summary>
        InklingConvBatch = 39,
        /// <summary>Inkling 2's DSpark pick: logits = base [padded, lanes] (any column stride) + fold [padded, lanes] + bias
        /// [padded], their first Ip[0] (vocab) entries' argmax and the probability there of softmax(Fp[0] tanh(logits / Fp[0])).
        /// Results: the pick [lanes] (I32), its probability [1, 1, lanes] and the pick as F32 [1, lanes].</summary>
        InklingDraftPick = 40,
        /// <summary>Inkling 2's relative-bias table in F16: W [rel, extent + 1] (F32) by r [rel, heads, rows] (F32, any row
        /// strides) -> [extent + 1, heads, rows] (F16), each entry the dot of W's column and the head and row's r.</summary>
        InklingRelTable = 41,
        /// <summary>A rotary embedding of interleaved pairs from tables, its results half-split (Qwen-Image-2.1's): x [D, heads,
        /// rows] (F32, contiguous), cos and sin [D/2, rows]. Result [D, heads, rows]: per head, out[j] = x[2j] cos[j] - x[2j+1]
        /// sin[j] and out[D/2 + j] = x[2j+1] cos[j] + x[2j] sin[j], each product rounded before the sum (the region's ops:
        /// stride-2 views of the pairs, the tables broadcast over the heads, and a concatenation of the two halves). Rotating
        /// q and k by the same permutation leaves their products unchanged.</summary>
        PairRotary = 42,
        /// <summary>Gemma 4's routed experts (a MoE layer's routed branch): each row's top-K experts by the softmax of its router
        /// logits (a tie to the lower expert), their probabilities renormalized over the K and times each picked expert's scale
        /// where Ip[1] = 1, and the weighted sum of their GeGLU feed-forwards: down · (gelu(gate · x) * (up · x)) with gate and up
        /// the halves of one fused stack (gate first; ggml_gelu's tanh form). Inputs: x [n, rows] (the experts' normed input),
        /// the router logits [E, rows], the fused gate_up stack [n, 2 ff, E], the down stack [ff, n, E], then (Ip[1] = 1) the
        /// per-expert scales [E] (F32). Ip: K, scales. Result: [n, rows].</summary>
        GegluRoutedExperts = 43,
        /// <summary>A rotary embedding with a table per head (LTX 2.5's split RoPE, every head at its own frequencies): NeoX's
        /// half-split rotation over the whole head, of x RMS-normed over each whole row times its weight first where Ip[0] = 1.
        /// Inputs: x [D * heads, rows] (F32, contiguous), cos and sin [D/2, heads, rows] (F32, contiguous), then the norm's weight
        /// [D * heads]. Ip: normed. Fp: the norm's eps. Result [D, heads, rows]: out[j] = x[j] cos[j] - x[D/2 + j] sin[j] and
        /// out[D/2 + j] = x[D/2 + j] cos[j] + x[j] sin[j], each product rounded before the sum (the region's ops: a nested
        /// <see cref="RowNorm"/>, views of the two halves, products and a concatenation). An executor with a fused rotary kernel
        /// serves it with that kernel, in place on the norm's result.</summary>
        HeadRotary = 44,
        /// <summary>Per-head output gates (LTX 2.5's to_gate_logits): attn [D * heads, rows] times scale * sigmoid(logit) of its
        /// head and row. Inputs: attn and logits [heads, rows] (F32, contiguous). Fp: scale. Result [D * heads, rows]; the ops:
        /// the sigmoid, the scale and a multiply broadcast over each head's D values.</summary>
        HeadGate = 45,
        /// <summary>A row normalization as the backend's norm kernel computes it: Ip[0] 0 is the RMS norm x / sqrt(mean(x^2) +
        /// eps), 1 the layer norm (x - mean) / sqrt(var + eps), times a per-column weight [n] where Ip[1] = 1 (else a weight of
        /// ones). Inputs: x [n, rows] (F32, contiguous), then the weight. Fp: eps. Result [n, rows]. The ops: ggml's rms_norm or
        /// norm, then the weight's multiply; a tensor executor serves it with its norm kernel, the weight in the same pass.</summary>
        RowNorm = 46,
        /// <summary>Unmasked attention in F32 throughout (no F16 narrowing of K or V): softmax(scale q k^T) v per head over q [D,
        /// heads, rows] and k and v [D, heads, keys] (F32, contiguous), then, with a fourth input, per-head output gates (a nested
        /// <see cref="HeadGate"/>: the logits [heads, rows], Fp[1] its scale). Fp: scale, the gates' scale. Result [D * heads,
        /// rows]. The ops: an F32 flash attention (and the gates' ops); a tensor executor serves it with its F32 attention over
        /// bounded score scratch, gating the result in place.</summary>
        FullAttention = 47,
        /// <summary>GPT-OSS's routed experts (a MoE layer's feed-forward): each row's top-K experts by its router logits (a tie to
        /// the lower expert), the softmax over those K as the route weights, and the weighted sum of their clamped SwiGLU
        /// feed-forwards: down · swiglu_oai(gate · x + gate bias, up · x + up bias) + down bias, each expert's biases its own
        /// (<see cref="GraphOp.SwigluOai"/> at Fp alpha and limit). Inputs: x [n, rows] (the experts' normed input), the router
        /// logits [E, rows] (their bias added), the gate, up and down stacks [n, ff, E], [n, ff, E], [ff, n, E], then the biases
        /// (F32) [ff, E], [ff, E], [n, E]. Ip: K, whether the down bias is added (0 on a tensor-parallel rank past the first, whose
        /// partial the all-reduce sums). Fp: alpha, limit. Result: [n, rows].</summary>
        OaiRoutedExperts = 48,
        /// <summary>A diffusion transformer's unmasked attention over q, k and v [D * heads, rows] (contiguous projections; k and
        /// v may have other rows than q: a cross-attention's text), with (Ip[0] = 1) q and k first rotated pair by pair: each
        /// head's pairs (2j, 2j + 1) by the row's angle, from cos and sin [D, rows] that repeat each pair's value (cos[2j] =
        /// cos[2j + 1]). Inputs: q, k, v, then with rotation cos and sin. Ip: rotate, heads. Fp: scale. Result: [D * heads, rows].
        /// The ops (<see cref="GraphDitRegions.PairRotaryAttention"/>) are Wan's native graph: the rotated q and k written half
        /// against half (the even results, then the odd: a permutation of each head's dims both share, so their products are
        /// the same), K and V cast to F16, an F32-accumulated flash attention. A tensor executor serves it as the retired direct
        /// Wan DiT ran it: q and k rotated in place, then its attention (a streaming kernel, or chunked GEMMs past 100 GFLOP).</summary>
        PairRotaryAttention = 49,
        /// <summary>Several sequences' one-row causal convolutions of one gated delta-net layer (a decode step of several
        /// sequences, each on its own conv window): per sequence the concatenation of its window [taps - 1, channels] with its
        /// row, the <see cref="GraphOp.SsmConv"/>, and the window advanced past the row (a copy of the concatenation's last
        /// taps - 1 rows into the window, an effect); the sequences' results concatenated along the rows. Inputs: x
        /// [channels, n] (each sequence's row, at any row stride), the kernel [taps, channels], then each sequence's window, in
        /// order. Result: [channels, n] (no activation). An executor may run every sequence's in one dispatch, advancing the
        /// windows in place.</summary>
        DeltaNetDecodeConvs = 50,
        /// <summary>Several sequences' one-row delta-rule steps of one gated delta-net layer (a decode step, each sequence on its
        /// own state): per sequence its <see cref="GraphOp.GatedDeltaNet"/> over its row of q, k, v, g and beta and its state,
        /// the new state copied back (an effect); the outputs side by side. Inputs: q, k [dk, kHeads, 1, n], v [dv, vHeads, 1,
        /// n], g, beta [1, vHeads, 1, n] (each sequence's at any stride), then each sequence's state [dk, dv, vHeads], in
        /// order. Result: [dv, vHeads, n]. An executor may run every sequence's in one dispatch, updating the states in place;
        /// each sequence's values are its op's.</summary>
        DeltaNetDecodeScans = 51,
        /// <summary>DeltaNetDecodeConvs followed by SiLU over the packed QKV rows. The inner convolution region
        /// remains available to executors that run the activation separately.</summary>
        DeltaNetDecodeActivatedConvs = 52,
        /// <summary>DeltaNetDecodeScans from packed, convolved QKV rows and untransformed gates. Inputs: QKV [dk * kHeads
        /// * 2 + dv * vHeads, n], raw alpha and beta [vHeads, n], dt bias and decay coefficient [vHeads], then each
        /// sequence's state [dk, dv, vHeads]. Ip: dk, kHeads, dv, vHeads. Fp: Q/K normalization epsilon. The fallback
        /// prepares the Q/K norms and gates and runs DeltaNetDecodeScans.</summary>
        DeltaNetDecodePackedScans = 53,
        /// <summary>A batch of single-query dense attentions over independent F16 cache windows. Inputs: queries
        /// [d, heads, sequences], then each sequence's K and V windows [d, keys, kvHeads] and F16 additive mask [keys].
        /// Fp: dot-product scale. Result: F32 [d * heads, sequences]. The fallback is each sequence's masked
        /// FlashAttnExt and the row join.</summary>
        BatchedDenseDecodeAttention = 54,
        /// <summary>One raw QSA indexer key and its last complete pooled block per sequence. Inputs: raw keys
        /// [128, sequences], F32 norm weight, then each sequence's F16 [256, capacity] cache, scalar I64 write row
        /// and I32 rotary position of its last complete block. Ip: NeoX rotary width. Fp: RMS epsilon, frequency base,
        /// frequency scale and attention factor. A consumer schedules the region's sole result as an effect. Where the executor
        /// takes steps of more rows (<see cref="GraphCapabilities.StepAttentionRows"/>): the raw keys of every sequence's rows, one
        /// sequence after another, each with its I64 write rows and the rotary positions of its last complete blocks (its write rows
        /// again where it has none); Ip goes on with the cells of a block and then the blocks of each sequence.</summary>
        BatchedQsaKeys = 55,
        /// <summary>Store one prepared K/V row into each sequence's own F16 caches. Inputs: F32 K and V rows
        /// [d, kvHeads, sequences], followed by each sequence's F16 K and V caches and scalar I64 write row.
        /// The caller schedules the region's sole result as an effect.</summary>
        BatchedDecodeKvStores = 56,
        /// <summary>Qwen4 PLE single-token short convolution, causal history update and residual addition.
        /// Inputs: normalized and gated rows, stream, tap weights, then per-sequence F32 histories.
        /// Ip: dilation. Result: updated stream rows.</summary>
        BatchedPleConv = 57,
        /// <summary>Starts an independent shared expert on a CUDA stream. Inputs: x [hidden, rows] and the
        /// gate, up and down weights. Result: the expert's ungated F32 output [hidden, rows].</summary>
        SharedExpertFork = 58,
        /// <summary>Waits for a SharedExpertFork before reading its results. Inputs: shared expert output,
        /// routed expert output, and the original x. Result aliases the shared expert output.</summary>
        SharedExpertJoin = 59,
        /// <summary>Qwen4 PLE CUDA lookup from a retained read-only FP8 table. The I32 input holds 16 row IDs per sequence.
        /// Ip names the registered table. Result: F32 [2048, sequences]. Emitted only after table registration succeeds.</summary>
        PleUvaLookup = 60,
        /// <summary>Join contiguous F32 row groups of the same width in sequence order.</summary>
        PrefillRowJoin = 61,
        /// <summary>Short prompt GDN scans with separate F32 state per sequence. Inputs repeat Q, K, V, scalar gate,
        /// beta and live state for each sequence. Outputs are each sequence's score rows and the live states advance in place.
        /// A trailing 1 after the sequence lengths asks for one flat result in sequence order.</summary>
        DeltaNetPrefillScans = 62,
        /// <summary>Depthwise causal F32 convolution and SiLU over a prompt chunk. Inputs are activations
        /// [channels, rows], preceding history [taps - 1, channels] and weights [taps, channels].
        /// Outputs are [channels, rows] and the next history [taps - 1, channels]. No state is mutated.</summary>
        PrefillCausalConvSilu = 63,
        /// <summary>Normalize each of hc streams separately and multiply by its F32 gamma. Inputs: residual streams
        /// [hc * n, rows], gamma [hc * n]. Ip: n, hc. Fp: eps. Result: F32 [hc * n, rows]. A preceding
        /// <see cref="HcScatter"/> may prepare this result with the same gamma and epsilon.</summary>
        HcNorm = 64,
        /// <summary>Weighted sum of routed expert projections. Inputs: F32 projections [hidden, K, rows], router weights
        /// [1, K, rows] and optional outer expert scales [1, K, rows]. Each route is multiplied by its outer scale first,
        /// if present, then by its router weight. Products are rounded separately and added in route order, starting
        /// with the first route. Result: F32 [hidden, rows]. GGML CUDA can fuse the product into its native reduction
        /// for eligible resident experts, with Ip[0] = 1 for decode and 2 for speculative verification.</summary>
        MoeWeightedReduce = 65,
        /// <summary>Largest 16 DFlash2 selector logits per row in descending radix order, then ascending token ID.
        /// Input: F32 logits [vocabulary, rows]. Result: I32 token IDs [16, rows].</summary>
        DFlashSelectorTop16 = 66,
        /// <summary>Hyper-connection up projection for one, two, or four rows. Inputs: F32 low-rank activation and Q6_K matrix.
        /// Result: F32 projected gates.</summary>
        HcThinQ6Up = 68,
        /// <summary>The two packed gated-delta projections read the same input row. Inputs: F32 activation,
        /// Q5_K [QKV | gate] weights, and Q8_0 [beta | alpha] weights. Results: the two F32 products.</summary>
        SharedGdnDecodeProjections = 69,
        /// <summary>Exact greedy selection over a Q6_K projection using a losslessly prepared screening plane.
        /// Inputs: the ordinary logits node and the packed screening weights. Result: one I32 token ID.</summary>
        Q6ScreenedGreedy = 70,
        /// <summary>GLM-5.3 Flash's pool keys at selection (the shared pooled selection's at-selection form with
        /// <c>GraphPooledKeys.SoftmaxGated</c>): for pool b and channel c, the sum over its R members m (slot order) of
        /// <c>key_m[c] · softmax_m(gate_m[c] + ape[c, m])</c>, each member's [key (d) | gate (d)] read from its row of the indexer
        /// cache. Inputs: the cache [rowWidth, capacity] (rows from offset 0), the members I32 [R · pools] (a pool's in slot order;
        /// a pool not complete in the window reads row 0) and the per-slot embedding ape [d, R] (F32). Ip: d, R, pools, rowWidth.
        /// Result: the pool keys [d, 1, pools] (F32).</summary>
        SoftmaxGatedPoolKeys = 71,
        /// <summary>A Sinkhorn hyper-connection site's read whose block takes its own pre gate (GLM-5.3 Flash's blocks:
        /// <c>SinkhornHyperConnections.Gates</c>, the streams collapsed by the pre gate, then the block's RMS norm): the mixes
        /// <c>fn · rms(streams)</c>, the gates and the Sinkhorn-normalized stream mix, the streams collapsed and normed with the
        /// block's norm weight. Inputs: the streams [hc · n, rows], fn [hc · n -> (2 + hc) · hc] (a quantized weight or F32), the
        /// site's scales [3] and base [(2 + hc) · hc], the block's norm weight [n]. Ip: n, hc, the Sinkhorn rounds. Fp: the RMS
        /// epsilon (the streams' and the block's), the gates' epsilon. Results: the normed block input [n, rows], the post gate
        /// [hc, rows] and the stream mix [hc (dst), hc (src), rows].</summary>
        SinkhornHcRead = 72,
        /// <summary>GLM-5.3 Flash's KDA per-channel log decay: <c>lb · sigmoid(-((f + dt) · a))</c>, f the low-rank decay product
        /// [d · heads, rows], dt its bias [d · heads], a the per-head <c>ssm_a</c> [heads]. Inputs: f, dt, a. Ip: d, heads. Fp: lb.
        /// Result: [d, heads, rows].</summary>
        KdaDecay = 73,
        /// <summary>One row of each of several sequences into a cache of its own. Inputs: F32 rows [width, sequences], then each
        /// sequence's F16 cache [cacheWidth, cells] and the scalar I64 cell its row goes to. Ip: the cache column the rows begin
        /// at. The ops are a SetRows a sequence; the caller schedules the region's sole result as an effect.</summary>
        SequenceRowWrites = 74,
        /// <summary>Rows of several sequences' own caches, side by side. Inputs: each sequence's F16 cache [cacheWidth, cells] and
        /// I32 cells [rows]. Ip: the columns read, from the first on. Result: F32 [columns, rows * sequences]. The ops are a
        /// GetRows a sequence and their join.</summary>
        SequenceRowReads = 75,
        /// <summary>A gated delta-net layer's whole mixer in a step of few rows, from its input projections to the gated output:
        /// the gates, the causal convolution and its SiLU, the norms of Q and K, the delta rule and the gated norm. Its ops are
        /// what the layer emits without it, the regions among them nested in it. Inputs: qkv [channels, rows], z [dv * vHeads,
        /// rows], alpha and beta [vHeads, rows] (each at any stride from one row to the next: blocks of one packed projection),
        /// the conv kernel [width, channels], dt and a [vHeads] and the norm weight [dv]. Then, in the rows form (no windows), the
        /// conv window [width - 1, channels] and the state [dk, dv, vHeads] of a sequence for each row, both moved on past it
        /// inside the region. In the window form (the rows are the sequences' verify windows, one after another) each sequence's
        /// conv window and state, which stay as they are, the planes its scan inputs are saved in ([saved rows] of q, k, v, the
        /// gates' logs and the betas, one after another) and its conv history [width - 1 + its rows, channels], both written: what
        /// the windows' commit reads (<see cref="IHostStateGraphExecutor.TryCommitDeltaNetWindows"/>, <see cref="DeltaNetCommit"/>).
        /// Ip: dk, kHeads, dv, vHeads, the output gate (0 silu, 1 sigmoid), the conv width, the windows (0: the rows form), then
        /// each window's rows and saved rows. Fp: eps. Result: the gated output [dv, vHeads, rows].</summary>
        DeltaNetStep = 76,

        /// <summary>The greedy walk through a DFlash2 drafter's candidates, over the blocks of one or more requests: at every position
        /// the score of candidate c is unary[c] + &lt;p * h, successor[c]&gt;, p being the predecessor row of the candidate that the
        /// position before chose (the anchor's at the first), and the highest score is chosen. Inputs, a position's rows its requests' in
        /// order: the unary scores and the candidates' token ids as F32 values [k, positions * requests], their successor and their
        /// predecessor rows [rank, k * positions * requests] (the successors again where there is one position), the projected rows
        /// [rank, positions * requests] and the anchors' predecessor rows [rank, requests]. Ip: k, rank, positions, requests. Results:
        /// every position's token ids [requests], then the probability of every position's choice [requests].</summary>
        DFlashSelectorWalk = 77,

        /// <summary>A layer's attention in a step of few rows a sequence, from its projections to the gated output: the norms and the
        /// rotary of Q and K, the writes into each sequence's F16 caches, every row's attention over its own sequence's cells up to its
        /// own, and the output times the sigmoid of the gate. Its ops are what the layer emits without it, the regions among them nested
        /// in it. Inputs: q [d, heads, rows], k and v [d, kvHeads, rows] (blocks of the projections, at any stride from one row to the
        /// next), the F32 norm weights of q and k [d], the I32 positions [rows], the gate like q where there is one; then each sequence's
        /// K and V caches [d, capacity, kvHeads] and the I64 cells of its rows. Ip: whether there is a gate, the NeoX rotary's width, the
        /// cells of the longest window, the sequences. Fp: the norms' eps, the rotary's base, frequency scale and attention factor, the
        /// scores' scale. Result: [d * heads, rows].</summary>
        StepAttention = 78,

        /// <summary>A block drafter's attention over its rings, of one layer and every request's block of the step, from its projections
        /// on: the norms and the rotary of Q and K, the writes into each request's F16 rings, and every row's attention over the cells of
        /// its request's ring that the block's mask leaves open to it. Its ops are what the layer emits without it, the regions among them
        /// nested in it. Inputs: q [d, heads, rows], k and v [d, kvHeads, rows], the F32 norm weights of q and k [d], the I32 positions
        /// [rows], a pair a row [2 * rows] (I32: the first open cell, and how many are open from there on, round the ring's end); then each
        /// request's K and V rings [d, capacity, kvHeads], all of one capacity, and the I64 cells of its rows. Ip: the NeoX rotary's width,
        /// the requests. Fp: the norms' eps, the rotary's base, frequency scale and attention factor, the scores' scale. Result:
        /// [d * heads, rows].</summary>
        RingStepAttention = 79,

        /// <summary>Rows' keys and values of one drafter layer into each request's rings (a verify step's rows, the context of the next
        /// draft): the norm and the rotary of K and the writes. Inputs: k and v [d, kvHeads, rows], the F32 norm weight [d], the I32
        /// positions [rows], then each request's K and V rings [d, capacity, kvHeads] and the I64 cells of its rows. Ip: the NeoX rotary's
        /// width, the requests. Fp: the norm's eps, the rotary's base, frequency scale and attention factor. Result: the last write, to be
        /// taken as an effect.</summary>
        RingKeys = 80,

        /// <summary><see cref="StepAttention"/> of a layer whose rows select the cells they see by an index of their sequence's blocks
        /// (a block: consecutive cells, one key in the row of its last cell): of the blocks complete at its own cell a row sees those that
        /// its index queries score highest (the sum over the queries of the positive products with the block's key), and the cells behind
        /// the last of them up to its own. A row with no more such blocks than it keeps sees all its cells, whatever the scores. Inputs:
        /// those of <see cref="StepAttention"/> up to the gate, then the rows' index queries as projected [i, queries, rows] and the F32
        /// weight of their norm [i] (they turn as Q does); then each sequence's K and V caches, the I64 cells of its rows and its index
        /// [2 * i, capacity] (F16: a cell's own key, then its block's). Ip: whether there is a gate, the rotary's width, the cells of the
        /// longest window, the cells of a block, the blocks a row keeps, the sequences. Fp and result: those of <see cref="StepAttention"/>.</summary>
        SelectedStepAttention = 81,

        /// <summary>Qwen4's n-gram layer in a step of a prompt's rows, behind the products of the rows' n-gram embeddings: the norms of
        /// their keys and of the streams, each stream's gate out of the product of the two, the gated values, their causal convolution over
        /// the rows <c>distance</c> apart and its SiLU, and the sum of all with the streams; each sequence's history moves on past its rows
        /// inside the region. Its ops are what the layer emits without it. Inputs: the streams [n * hc, rows], the keys [n * hc, rows], the
        /// values [n, rows], the F32 gammas [n * hc] of the keys', the streams' and the gated values' norms, the taps [n * hc, taps]; then
        /// each sequence's history [n * hc, (taps - 1) * distance], the last normed gated values. Ip: n, hc, taps, distance, then each
        /// sequence's rows. Fp: the norms' eps, the scores' floor. Result: the streams [n * hc, rows].</summary>
        NgramLayer = 82,

        /// <summary>A gated delta-product layer's whole mixer (Mistral 5's recurrent layers), from its input projections to the gated, normed
        /// output its output projection takes: the causal convolution over [q | k | v] and its SiLU, the norms of the queries and keys, a
        /// token's decay and its <c>updates</c> Householder updates of a state [dk, dv] a head, the read of the state by the query, the gate
        /// and the RMS norm a head. Its ops are what the layer emits without it. Inputs: q [dk * heads, rows], k [dk * heads * updates, rows]
        /// (every head's keys of the first update, then the next's), v [dv * heads * updates, rows] in the same order, the gate's logits
        /// [dv * heads, rows], the decays' [heads, rows] and the betas' [heads * updates, rows], the taps [width, channels] of the channels
        /// [q | k | v], dt and a [heads] and the output norm's weight [dv * heads]. Then for each sequence its conv window [width - 1,
        /// channels] and its state [dk, dv, heads], and of a verify window also the planes its operands are saved in (its saved rows of the
        /// convolved channels, of the decays' logs and of the betas, one after another) and its conv history [width - 1 + its rows, channels].
        /// A sequence without planes moves its window and state on past its rows inside the region; a verify window reads both and writes its
        /// planes and history, what <see cref="DeltaProductCommit"/> reads. Where the windows' proposals branch, behind all of these for each
        /// window the columns of its history in which its rows' convolutions find their inputs, I32 [its rows * the conv width], every row's
        /// oldest one first (<see cref="GraphCapabilities.BranchingDeltaProducts"/>): the one before a row's own is that of the row it follows,
        /// whose state it reads. Ip: dk, dv, heads, updates, the conv width, then each sequence's
        /// rows and saved rows (0: no verify window). Fp: the output norm's eps, the keys' eps, the least log decay (none from 0 on). Result:
        /// [dv * heads, rows].</summary>
        DeltaProduct = 83,

        /// <summary>The commit of <see cref="DeltaProduct"/>'s verify windows, any number of them on any layers of one shape: each state over the
        /// kept rows of its window, and the conv window after them. Inputs, for each window: its conv window, state, saved planes and history,
        /// as there; behind them, for windows whose proposals branched, each one's kept rows in order, I32 [kept rows] (else its first ones).
        /// Ip: dk, dv, heads, updates, the conv width, then each window's rows, saved rows and kept rows. Fp: the keys' eps. No result: the
        /// region writes the states and conv windows.</summary>
        DeltaProductCommit = 84,

        /// <summary>A sublayer's read of a residual of several streams with constant weights (Mistral 5's wide residual): the RMS norm of the
        /// streams' weighted sum, <c>rms_norm(sum over c of read_c stream_c) gain</c>. Inputs: the streams [n * streams, rows], stream c at
        /// elements [c n, (c + 1) n) of a row, and the gain [n]. Ip: n, the streams. Fp: the read weights, then eps. Result: [n, rows].</summary>
        WideRead = 85,

        /// <summary>A sublayer's write into such streams: <c>stream_c = keep_c stream_c + add_c output</c>. Inputs: the streams [n * streams, rows]
        /// and the sublayer's output [n, rows]. Ip: n, the streams. Fp: the keep weights, then the add weights. Result: the streams.</summary>
        WideWrite = 86,

        /// <summary>The cells that a lightning indexer picks for a sparse attention's rows (Mistral 5's): of those that a row sees, the ones with the
        /// highest scores, the sum over the indexer's heads of <c>weight relu(q_head . key)</c>, of equal ones the first. Inputs: the queries
        /// [d, heads, rows], the cells' keys [d, 1, cells] as their cache holds them, the heads' weights [heads, rows] and the mask
        /// [cells, rows]. Ip: the picks a row. Result: [picks, rows] (I32) in any order; a row that sees fewer has further ones that its mask
        /// closes, or none (-1).</summary>
        IndexPicks = 87,
    }

    /// <summary>One recorded entry of a program. Leaves and ops are nodes (numbered in order);
    /// effects, outputs and aliases refer to them.</summary>
    public readonly struct GraphNode
    {
        public GraphNodeKind Kind { get; init; }
        public GraphOp Op { get; init; }
        public int[] Srcs { get; init; }
        public long[] Ip { get; init; }
        public float[] Fp { get; init; }
        public GraphLeafRole Role { get; init; }
        public int Format { get; init; }
        public long[] Ne { get; init; }
        /// <summary>A leaf's bytes (its identity for Weight and State; null for Input).</summary>
        public IntPtr Data { get; init; }
        public long Bytes { get; init; }
        /// <summary>The node an effect, output or alias refers to.</summary>
        public int Node { get; init; }
        /// <summary>A leaf's object for backends that run on tensors: the <see cref="Tensor"/> of a weight
        /// or state, or the <see cref="IGraphWeight"/> of a quantized weight (null for inputs).</summary>
        public object? Handle { get; init; }
    }

    /// <summary>A recorded program: what one step computes, independent of any backend.</summary>
    public sealed class GraphProgram
    {
        internal GraphProgram(GraphNode[] entries, int nodeCount, long[] outputFloats, bool replayable, bool reorder,
            (ulong, ulong) signature, bool floatProducts = false, bool wideTokenProducts = false,
            bool q8Nvfp4Activations = false, bool backendFusions = false, bool q8Mxfp4Activations = false)
        {
            BackendFusions = backendFusions;
            Entries = entries;
            NodeCount = nodeCount;
            OutputFloats = outputFloats;
            Replayable = replayable;
            Reorder = reorder;
            Signature = signature;
            FloatProducts = floatProducts;
            WideTokenProducts = wideTokenProducts;
            Q8Nvfp4Activations = q8Nvfp4Activations;
            Q8Mxfp4Activations = q8Mxfp4Activations;
        }

        public IReadOnlyList<GraphNode> Entries { get; }
        public int NodeCount { get; }
        /// <summary>F32 values of each output, in output order.</summary>
        public long[] OutputFloats { get; }
        /// <summary>The program runs again with new inputs (its plan keeps its own memory).</summary>
        public bool Replayable { get; }
        /// <summary>The backend may reorder independent work for concurrency.</summary>
        public bool Reorder { get; }
        /// <summary>A hash of everything that shapes the program (not its per-run input values).</summary>
        public (ulong, ulong) Signature { get; }
        /// <summary>
        /// The products of block-format weights keep their activations in F32 (<see cref="GraphProgramBuilder.FloatProducts"/>):
        /// an executor whose own kernels for them would round the activations first multiplies an F32 copy of the weight's
        /// values instead. The direct CUDA executor's int8 tensor-core products quantize them to q8_1, and its prompt-size F16
        /// GEMM rounds them to half. The managed executor's q8_0 product is an integer dot. A network's choice, for one held to
        /// an F32 oracle; the decoder's steps leave it off. MLX's compressed products round the activations to half from a few
        /// rows on, and an F16 weight's GEMM computes in half: there such a program takes MLX's F32-activation routes. The GGML
        /// builders run as before.
        /// </summary>
        public bool FloatProducts { get; }
        /// <summary>The program's products have thousands of rows (a diffusion denoiser's step over a whole image): an
        /// executor may run its weight products on wide-GEMM routes it keeps for that, serve regions it fuses only at that
        /// width, and drop a power-of-two scale pair around a product such a route takes, which keeps F32's exponent range
        /// (<see cref="GraphProgramBuilder.MarkWideTokenProducts"/>). The GGML executor's on ggml_cuda: cuBLAS BF16 or int8
        /// products, cuDNN attention, and the diffusion-transformer regions as its fused nodes, on the routes its policy
        /// gives the program's <see cref="WideTokenProfile"/> (or its defaults); elsewhere it changes nothing.</summary>
        public bool WideTokenProducts { get; }
        /// <summary>The program's NVFP4 products quantize their activation rows to 8 bits, prompt rows included (the model's
        /// <see cref="Nvfp4PromptActivations.Q8"/>; <see cref="GraphProgramBuilder.MarkQ8Nvfp4Activations"/>). The GGML
        /// executor asks ggml for it per product (<c>ggml_prec_set_src(product, GGML_PREC_Q8, 1)</c>), which ggml-cuda's
        /// product kernels honour on Blackwell instead of their native NVFP4 activations; on every other route the
        /// activations are 8-bit already.</summary>
        public bool Q8Nvfp4Activations { get; }
        /// <summary>The program's MXFP4 products quantize their activation rows to 8 bits, as
        /// <see cref="Q8Nvfp4Activations"/> does its NVFP4 products' (the model's <see cref="Nvfp4PromptActivations.Q8"/>, and the
        /// shared decoder's decode rows and verify windows on ggml_cuda, which ask it for both FP4 types;
        /// <see cref="GraphProgramBuilder.MarkQ8Mxfp4Activations"/>). ggml-cuda runs an MXFP4 product
        /// of more rows than its matvec takes on MXFP4 activations (W4A4) on Blackwell unless asked otherwise; every other route
        /// quantizes them to 8 bits already.</summary>
        public bool Q8Mxfp4Activations { get; }

        /// <summary>The backend's own fusions of this program's chains get the allocation dependencies they ask for
        /// (<see cref="GraphProgramBuilder.MarkBackendFusions"/>): the GGML executor on ggml-cuda runs the backend's graph optimizer
        /// hook before allocating (ggml_backend_cuda_graph_optimize: no reorder without GGML_CUDA_GRAPH_OPT), so a fusion whose
        /// inputs the allocator would otherwise have handed to its output (the routed experts' weighted sum,
        /// moe_weighted_reduction) runs as one kernel at every width. A family opts in where it measured it.</summary>
        public bool BackendFusions { get; }

        /// <summary>The outputs every run of the program leaves on the device for the next stage (a whole-layer stage's rows,
        /// <see cref="IGraphStageOutputs.DeviceOutputs"/>; <see cref="GraphProgramBuilder.MarkDeviceOutputs"/>), or null: an
        /// executor that keeps them there needs no host memory for them. Part of the signature.</summary>
        public int[] DeviceOutputs { get; init; }

        /// <summary>The program is a decode step or a verify window of a decoder (every sequence's rows are its decode rows or a
        /// window of drafted tokens, no prompt rows; <see cref="GraphProgramBuilder.MarkRowSteps"/>): with the row-invariant
        /// steps on (TS_GGML_ROW_INVARIANT_DECODE), the GGML executor on ggml_cuda computes each of its rows as the one-row
        /// step computes it. Prompt chunks, drafters' steps and every other network's programs keep ggml's kernels. Part of
        /// the signature.</summary>
        public bool RowSteps { get; init; }

        /// <summary>
        /// The program's products of INT4 weights quantized in groups of 256 (a <see cref="GraphFormat.Q4_K"/> matrix whose
        /// blocks each hold one scale and one offset) round each token's activations to INT8,
        /// every 256 values against their own peak (<see cref="GraphProgramBuilder.MarkTokenInt8Activations"/>). A group-256 INT4
        /// checkpoint is trained with dynamic INT8 activations at one scale a token; the products sum a group at a time, so a
        /// scale a group costs nothing and is nearer the values: on Muse-Glimmer 1.5 30B it gives the perplexity of unrounded
        /// activations (8.758 against 8.765 on ggml_metal), one a token 0.9% more. An executor with INT8 x INT4 kernels for a
        /// product's shape runs it so; every other product, weight and executor runs as stored. Part of the signature.
        /// </summary>
        public bool TokenInt8Activations { get; init; }

        /// <summary>
        /// The program forwards prompt rows, and its products of them with dense K-quant matrices may round the rows to INT8, every 32
        /// inputs against their own peak (<see cref="GraphProgramBuilder.MarkPromptInt8Activations"/>), as ggml-cuda and ggml-cpu do with
        /// every such product: the neural accelerators of an M5 take half the time then. An executor with kernels that gain by it uses them;
        /// every other product and executor runs as stored. A family opts in where it measured the quality. Part of the signature.
        /// </summary>
        public bool PromptInt8Activations { get; init; }

        /// <summary>
        /// The program's products of a few rows with quantized matrices may run together where they read the same rows
        /// (<see cref="GraphProgramBuilder.MarkGroupedRowProducts"/>): an executor with a kernel for it rounds the rows once and passes over
        /// all of the matrices in one launch; the values are those of one product after the other. On a GPU a short product is mostly the
        /// wait between two launches: a decode step of Mistral 5 makes some 400 products on an A40. A family opts in where it measured the
        /// gain. Part of the signature.
        /// </summary>
        public bool GroupedRowProducts { get; init; }

        /// <summary>The tuning a <see cref="WideTokenProducts"/> program's family measured for it, as a backend-neutral key
        /// (<see cref="GraphWideTokenProfile"/>; part of the signature), or null: each backend's defaults. What it means on a
        /// backend is that backend's lowering policy, not the IR's.</summary>
        public GraphWideTokenProfile? WideTokenProfile { get; init; }
    }

    /// <summary>
    /// Records a <see cref="GraphProgram"/>. In hash-only mode nothing is kept but the signature, so
    /// a caller can look up a compiled plan for a step before recording it.
    /// </summary>
    public sealed class GraphProgramBuilder : IGraphOpEmitter
    {
        private List<GraphNode>? _entries;
        private readonly List<long> _outputs = new();
        private ulong _h1 = 14695981039346656037UL, _h2 = 0x9E3779B97F4A7C15UL;
        private ulong _s1 = 14695981039346656037UL, _s2 = 0x9E3779B97F4A7C15UL;
        private bool _signatureOnly;
        private bool _wideTokenProducts;
        private int[] _deviceOutputs;
        private bool _q8Nvfp4Activations;
        private bool _q8Mxfp4Activations;
        private bool _backendFusions;
        private bool _rowSteps;

        public GraphProgramBuilder(bool record) => _entries = record ? new List<GraphNode>() : null;

        /// <summary>The program will carry <see cref="GraphProgram.WideTokenProducts"/>. Part of the signature (also of a hash-only
        /// trace, so a plan looked up by it is a program that has the attribute); before any entry, so an executor that
        /// lowers as entries arrive knows it from the start.</summary>
        public void MarkWideTokenProducts()
        {
            if (NodeCount != 0 || _outputs.Count != 0)
                throw new InvalidOperationException("WideTokenProducts is a program attribute: mark it before the first entry.");
            if (_wideTokenProducts) return;
            _wideTokenProducts = true;
            Mix(9);
        }

        /// <summary><see cref="MarkWideTokenProducts"/> with the family's measured tuning (<see cref="GraphProgram.WideTokenProfile"/>):
        /// its key is part of the signature (also of a hash-only trace), so programs whose profiles a backend lowers differently
        /// never share a cached plan.</summary>
        public void MarkWideTokenProducts(GraphWideTokenProfile profile)
        {
            ArgumentNullException.ThrowIfNull(profile);
            MarkWideTokenProducts();
            if (_profile != null) throw new InvalidOperationException("A program's wide-token profile is marked once.");
            _profile = profile;
            Mix(12);
            Mix(profile.Key);
        }

        private GraphWideTokenProfile? _profile;

        /// <summary>The profile <see cref="MarkWideTokenProducts(GraphWideTokenProfile)"/> marked, or null.</summary>
        public GraphWideTokenProfile? WideTokenProfile => _profile;

        /// <summary>Whether <see cref="MarkWideTokenProducts"/> was called.</summary>
        public bool WideTokenProducts => _wideTokenProducts;

        /// <summary>The program will carry <see cref="GraphProgram.Q8Nvfp4Activations"/>. Part of the signature; before any
        /// entry, as <see cref="MarkWideTokenProducts"/>.</summary>
        public void MarkQ8Nvfp4Activations()
        {
            if (NodeCount != 0 || _outputs.Count != 0)
                throw new InvalidOperationException("Q8Nvfp4Activations is a program attribute: mark it before the first entry.");
            if (_q8Nvfp4Activations) return;
            _q8Nvfp4Activations = true;
            Mix(10);
        }

        /// <summary>Whether <see cref="MarkQ8Nvfp4Activations"/> was called.</summary>
        public bool Q8Nvfp4Activations => _q8Nvfp4Activations;

        /// <summary>The program will carry <see cref="GraphProgram.Q8Mxfp4Activations"/>. Part of the signature; before any
        /// entry, as <see cref="MarkWideTokenProducts"/>.</summary>
        public void MarkQ8Mxfp4Activations()
        {
            if (NodeCount != 0 || _outputs.Count != 0)
                throw new InvalidOperationException("Q8Mxfp4Activations is a program attribute: mark it before the first entry.");
            if (_q8Mxfp4Activations) return;
            _q8Mxfp4Activations = true;
            Mix(14);
        }

        /// <summary>Whether <see cref="MarkQ8Mxfp4Activations"/> was called.</summary>
        public bool Q8Mxfp4Activations => _q8Mxfp4Activations;

        /// <summary>The program will carry <see cref="GraphProgram.BackendFusions"/>. Part of the signature; before any entry, as
        /// <see cref="MarkWideTokenProducts"/>.</summary>
        public void MarkBackendFusions()
        {
            if (NodeCount != 0 || _outputs.Count != 0)
                throw new InvalidOperationException("BackendFusions is a program attribute: mark it before the first entry.");
            if (_backendFusions) return;
            _backendFusions = true;
            Mix(11);
        }

        /// <summary>Whether <see cref="MarkBackendFusions"/> was called.</summary>
        public bool BackendFusions => _backendFusions;

        /// <summary>The program will carry <see cref="GraphProgram.RowSteps"/>. Part of the signature; before any entry, as
        /// <see cref="MarkWideTokenProducts"/>.</summary>
        public void MarkRowSteps()
        {
            if (NodeCount != 0 || _outputs.Count != 0)
                throw new InvalidOperationException("RowSteps is a program attribute: mark it before the first entry.");
            if (_rowSteps) return;
            _rowSteps = true;
            Mix(15);
        }

        /// <summary>Whether <see cref="MarkRowSteps"/> was called.</summary>
        public bool RowSteps => _rowSteps;

        /// <summary>The program will carry <see cref="GraphProgram.TokenInt8Activations"/>. Part of the signature; before any
        /// entry, as <see cref="MarkWideTokenProducts"/>.</summary>
        public void MarkTokenInt8Activations()
        {
            if (NodeCount != 0 || _outputs.Count != 0)
                throw new InvalidOperationException("TokenInt8Activations is a program attribute: mark it before the first entry.");
            if (_tokenInt8Activations) return;
            _tokenInt8Activations = true;
            Mix(16);
        }

        /// <summary>Whether <see cref="MarkTokenInt8Activations"/> was called.</summary>
        public bool TokenInt8Activations => _tokenInt8Activations;

        private bool _tokenInt8Activations;

        /// <summary>The program will carry <see cref="GraphProgram.PromptInt8Activations"/>. Part of the signature; before any
        /// entry, as <see cref="MarkWideTokenProducts"/>.</summary>
        public void MarkPromptInt8Activations()
        {
            if (NodeCount != 0 || _outputs.Count != 0)
                throw new InvalidOperationException("PromptInt8Activations is a program attribute: mark it before the first entry.");
            if (PromptInt8Activations) return;
            PromptInt8Activations = true;
            Mix(17);
        }

        /// <summary>Whether <see cref="MarkPromptInt8Activations"/> was called.</summary>
        public bool PromptInt8Activations { get; private set; }

        /// <summary>The program will carry <see cref="GraphProgram.GroupedRowProducts"/>. Part of the signature; before any entry, as
        /// <see cref="MarkWideTokenProducts"/>.</summary>
        public void MarkGroupedRowProducts()
        {
            if (NodeCount != 0 || _outputs.Count != 0)
                throw new InvalidOperationException("GroupedRowProducts is a program attribute: mark it before the first entry.");
            if (GroupedRowProducts) return;
            GroupedRowProducts = true;
            Mix(18);
        }

        /// <summary>Whether <see cref="MarkGroupedRowProducts"/> was called.</summary>
        public bool GroupedRowProducts { get; private set; }

        public bool Recording => _entries != null;

        /// <summary>Also hands every entry to this sink as it is recorded (a streaming executor).</summary>
        public IGraphSink? Sink { get; set; }

        private void Emit(int node, in GraphNode entry)
        {
            _entries?.Add(entry);
            Sink?.Entry(node, entry);
        }

        private bool Keeping => _entries != null || Sink != null;
        public int NodeCount { get; private set; }
        public int OutputCount => _outputs.Count;
        public (ulong, ulong) Signature => (_h1, _h2);

        /// <summary>The signature without the state leaves' identities: two steps that run the same kernels over different
        /// caches and states (another slot's) share it.</summary>
        public (ulong, ulong) StructuralSignature => (_s1, _s2);

        public void Mix(long value)
        {
            ulong v = unchecked((ulong)value);
            _h1 = (_h1 ^ v) * 1099511628211UL;
            _h2 = (_h2 ^ (v + 0x9E3779B97F4A7C15UL + (_h2 << 6) + (_h2 >> 2))) * 0xC2B2AE3D27D4EB4FUL;
            if (_signatureOnly) return;
            _s1 = (_s1 ^ v) * 1099511628211UL;
            _s2 = (_s2 ^ (v + 0x9E3779B97F4A7C15UL + (_s2 << 6) + (_s2 >> 2))) * 0xC2B2AE3D27D4EB4FUL;
        }

        public void Mix(ReadOnlySpan<long> values) { Mix(values.Length); foreach (long v in values) Mix(v); }

        public void Mix(ReadOnlySpan<int> values) { Mix(values.Length); foreach (int v in values) Mix(v); }

        public void Mix(ReadOnlySpan<float> values) { Mix(values.Length); foreach (float v in values) Mix(BitConverter.SingleToInt32Bits(v)); }

        public int Leaf(GraphLeafRole role, int format, ReadOnlySpan<long> ne, IntPtr data, long bytes, object? handle = null)
        {
            Mix(1); Mix((int)role); Mix(format); Mix(ne);
            if (role != GraphLeafRole.Input)
            {
                _signatureOnly = role is GraphLeafRole.State or GraphLeafRole.OverwrittenState;
                Mix(data.ToInt64());
                // The address of a state freed since may be another's: its plan is not this one's.
                if (_signatureOnly && handle is Tensor state) Mix(GraphIdentity.Of(state.Storage, state.StorageOffset).ToInt64());
                _signatureOnly = false;
                Mix(bytes);
            }
            if (Keeping) Emit(NodeCount, new GraphNode { Kind = GraphNodeKind.Leaf, Role = role, Format = format, Ne = ne.ToArray(), Data = data, Bytes = bytes, Handle = handle });
            return NodeCount++;
        }

        public int Op(GraphOp op, int a) => Op(op, stackalloc[] { a });

        public int Op(GraphOp op, int a, int b) => Op(op, stackalloc[] { a, b });

        /// <summary>Records <paramref name="op"/>. Its operand and parameter counts are checked against the graph schema
        /// (<see cref="GraphOpSchema"/>) here, in recording and hash-only mode alike, so a malformed op is refused while the
        /// program is built rather than when an executor reads past its arrays.</summary>
        public int Op(GraphOp op, ReadOnlySpan<int> srcs, ReadOnlySpan<long> ip = default, ReadOnlySpan<float> fp = default)
        {
            if (GraphOpSchema.Check(op, srcs.Length, ip.Length, fp.Length) is { } malformed) throw new ArgumentException(malformed);
            foreach (int src in srcs)
                if (src < 0 || src >= NodeCount) throw new ArgumentOutOfRangeException(nameof(srcs), $"{op}: source node {src} does not exist");
            Mix(2); Mix((int)op); Mix(srcs); Mix(ip); Mix(fp);
            if (Keeping) Emit(NodeCount, new GraphNode { Kind = GraphNodeKind.Op, Op = op, Srcs = srcs.ToArray(), Ip = ip.ToArray(), Fp = fp.ToArray() });
            return NodeCount++;
        }

        /// <summary>Run <paramref name="node"/> for its side effect (a cache or state write).</summary>
        public void Effect(int node)
        {
            Mix(3); Mix(node);
            if (Keeping) Emit(-1, new GraphNode { Kind = GraphNodeKind.Effect, Node = node });
        }

        /// <summary>Write <paramref name="node"/>'s result in place inside the state leaf
        /// <paramref name="baseLeaf"/> at <paramref name="offset"/> bytes; a backend that cannot runs the
        /// <paramref name="fallback"/> copy instead.</summary>
        public void Alias(int node, int baseLeaf, long offset, int fallback)
        {
            Mix(5); Mix(node); Mix(baseLeaf); Mix(offset); Mix(fallback);
            if (Keeping) Emit(-1, new GraphNode { Kind = GraphNodeKind.Alias, Node = node, Srcs = new[] { baseLeaf, fallback }, Bytes = offset });
        }

        /// <summary>A scheduling hint, not a computation: <paramref name="node"/> closes a unit of work (a
        /// layer). An executor that builds work lazily may start running what precedes it there; one
        /// that compiles the whole program ignores it. <paramref name="wait"/>: that executor finishes the work so far before
        /// it builds the next unit, so the program holds one unit's temporaries at a time.</summary>
        public void Boundary(int node, bool wait = false)
        {
            Mix(6); Mix(node);
            if (wait) Mix(1);
            if (Keeping) Emit(-1, new GraphNode { Kind = GraphNodeKind.Boundary, Node = node, Bytes = wait ? 1 : 0 });
        }

        /// <summary>
        /// Open a region of <paramref name="kind"/> over <paramref name="inputs"/> (nodes that exist now). The ops
        /// up to <see cref="EndFused"/> compute its results from the inputs alone; an executor with a kernel for the
        /// kind may run that instead, and nodes inside are then computed only if something else reads them. Writes
        /// inside it (effects, aliases) are the region's where its kind says so: the kernel makes them, else they run
        /// in order when the region closes.
        /// </summary>
        public void BeginFused(GraphFusion kind, ReadOnlySpan<int> inputs, ReadOnlySpan<long> ip = default, ReadOnlySpan<float> fp = default)
        {
            foreach (int src in inputs)
                if (src < 0 || src >= NodeCount) throw new ArgumentOutOfRangeException(nameof(inputs), $"{kind}: input node {src} does not exist");
            Mix(7); Mix((int)kind); Mix(inputs); Mix(ip); Mix(fp);
            if (Keeping) Emit(-1, new GraphNode { Kind = GraphNodeKind.Fused, Node = (int)kind, Srcs = inputs.ToArray(), Ip = ip.ToArray(), Fp = fp.ToArray() });
        }

        /// <summary>Close the open region; <paramref name="results"/> are its results in the kind's order.</summary>
        public void EndFused(ReadOnlySpan<int> results)
        {
            Mix(8); Mix(results);
            if (Keeping) Emit(-1, new GraphNode { Kind = GraphNodeKind.FusedEnd, Srcs = results.ToArray() });
        }

        /// <summary>A result of <paramref name="floats"/> F32 values; returns its output index.</summary>
        public int Output(int node, long floats)
        {
            Mix(4); Mix(node); Mix(floats);
            if (Keeping) Emit(-1, new GraphNode { Kind = GraphNodeKind.Output, Node = node, Bytes = floats });
            _outputs.Add(floats);
            return _outputs.Count - 1;
        }

        /// <summary>Outputs <paramref name="outputs"/> stay on the device at every run of the program (<see cref="GraphProgram.DeviceOutputs"/>).
        /// Part of the signature.</summary>
        public void MarkDeviceOutputs(int[] outputs)
        {
            ArgumentNullException.ThrowIfNull(outputs);
            Mix(13); Mix(outputs);
            _deviceOutputs = (int[])outputs.Clone();
        }

        /// <summary>The program's block-format products keep their activations in F32 (<see cref="GraphProgram.FloatProducts"/>).
        /// Set it before the first entry: it is part of the signature.</summary>
        public bool FloatProducts
        {
            get => _floatProducts;
            set
            {
                if (NodeCount != 0) throw new InvalidOperationException("FloatProducts is set before the program's first entry.");
                if (value && !_floatProducts) Mix(0x464C5450);   // "FLTP"
                _floatProducts = value;
            }
        }

        private bool _floatProducts;

        /// <summary>Keep the signature and the counts alone of what was recorded: a plan of an equal program was found.</summary>
        public void DropEntries() => _entries = null;

        public GraphProgram ToProgram(bool replayable, bool reorder)
        {
            if (_entries == null) throw new InvalidOperationException("A hash-only trace has no program.");
            return new GraphProgram(_entries.ToArray(), NodeCount, _outputs.ToArray(), replayable, reorder, Signature,
                floatProducts: _floatProducts, wideTokenProducts: _wideTokenProducts, q8Nvfp4Activations: _q8Nvfp4Activations,
                backendFusions: _backendFusions, q8Mxfp4Activations: _q8Mxfp4Activations)
            {
                WideTokenProfile = _profile,
                DeviceOutputs = _deviceOutputs,
                RowSteps = _rowSteps,
                TokenInt8Activations = _tokenInt8Activations,
                PromptInt8Activations = PromptInt8Activations,
                GroupedRowProducts = GroupedRowProducts,
            };
        }
    }
}
