// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models.Graph;

namespace TensorSharp.Models.WanVideo
{
    internal sealed partial class WanTransformer
    {
        private const long PrecisionF32 = 10;   // ggml's GGML_PREC_F32
        private const long F = sizeof(float);

        /// <summary>What one prediction's program reads.</summary>
        private sealed class StepValues
        {
            public float[] Tokens;    // [InTok, Seq]
            public float[] Context;   // [4096, 512]
            public float[] TSin;      // [256]
            public float[] TSin0;     // [256] or null
            public float[] Cos, Sin;  // [128, Seq]
            public int Seq, Seq0;
            public WanLoraSet.Bound Lora;
            // On the tensor executors, the large inputs as device tensors the transformer owns (bound as they are, not copied
            // through the session's host arrays every run): the tokens and conditioning written each prediction, the rotary
            // tables once a request - as the retired direct DiT uploaded them. Null on GGML (it binds the host arrays).
            public Tensor TokensT, ContextT, CosT, SinT;
        }

        /// <summary>The program of one prediction, in the executor's style.</summary>
        private void Emit(GraphEmitter e, StepValues s)
        {
            if (s.Lora != null) e.Mix(s.Lora.Generation);
            if (OnTensorExecutor) EmitDirect(e, s);
            else EmitGgml(e, s);
        }

        // ---------------------------------------------------------------- leaves

        private sealed class Leaves
        {
            public readonly Dictionary<(IntPtr, long, long), int> Nodes = new();
        }

        /// <summary>A weight leaf: on GGML the host bytes (the executor keeps their device copy under the address), on a tensor
        /// executor the weight itself (a matrix, for the direct products) or a device tensor of its values (a vector).</summary>
        private int Leaf(GraphEmitter e, Leaves leaves, WanWeight w)
        {
            if (leaves.Nodes.TryGetValue((w.Data, w.Ne0, w.Ne1), out int node)) return node;
            ReadOnlySpan<long> ne = w.Vector ? stackalloc long[] { w.Ne0 } : stackalloc long[] { w.Ne0, w.Ne1 };
            if (_tensorAllocator == null) node = e.HostWeight(w.Format, ne, w.Data, w.Bytes);
            else
            {
                object handle = w.Vector ? VectorTensor(w) : w;
                node = e.HostWeight(w.Format, ne, GraphIdentity.Of(handle), w.Bytes, handle);
            }
            leaves.Nodes[(w.Data, w.Ne0, w.Ne1)] = node;
            return node;
        }

        /// <summary>A vector's values as a device tensor of the tensor executor (made once, until the device copies go).</summary>
        private Tensor VectorTensor(WanWeight w)
        {
            if (_vectorTensors.TryGetValue(w.Data, out Tensor t)) return t;
            var values = new float[w.Ne0];
            Marshal.Copy(w.Data, values, 0, values.Length);
            t = new Tensor(_tensorAllocator, DType.Float32, w.Ne0);
            t.SetElementsAsFloat(values);
            _vectorTensors[w.Data] = t;
            return t;
        }

        /// <summary>A vector with the bound LoRA set's difference applied (its own F32 copy), else the checkpoint's.</summary>
        private static WanWeight VectorOf(WanWeight vector, WanLoraSet.Bound lora) =>
            vector != null && lora != null && lora.VectorFor(vector) is { } replaced ? replaced : vector;

        // ---------------------------------------------------------------- the GGML program

        /// <summary>
        /// The retired native graph (ggml_ops_wan.cpp wan_dit_build_graph) node for node: the patch embedding, the time MLP and its
        /// six-vector projection, the text MLP, each block's modulated self-attention (q/k RMS norms, the pair rotary written half
        /// against half, F16 K and V, flash attention where the backend runs it), its affine-normed cross-attention, its
        /// modulated GELU feed-forward in token chunks, and the modulated head. A step with two timesteps modulates tokens
        /// [0, seq0) with the second time embedding and joins the segments as the native graph did. The pair rotary is a
        /// <see cref="GraphFusion.PairRotary"/> region over each pair's angle (the native graph's products and sums: its
        /// ops read the pairs through views of one value a row, which the GGML executor lowers to the same bits).
        /// </summary>
        private void EmitGgml(GraphEmitter e, StepValues s)
        {
            GraphProgramBuilder b = e.Builder;
            WanDenoiserWeights w = _w;
            WanLoraSet.Bound lora = s.Lora;
            var leaves = new Leaves();
            int dim = w.Dim, heads = w.Heads, hd = WanLayout.HeadDim, seq = s.Seq, cl = WanLayout.TextLen;
            float eps = WanLayout.Eps, scale = 1.0f / MathF.Sqrt(hd);
            int s0 = s.Seq0;

            int Op(GraphOp op, int a) => b.Op(op, stackalloc[] { a });
            int Op2(GraphOp op, int a, int c) => b.Op(op, a, c);
            int Reshape(int x, params long[] ne) => b.Op(GraphOp.Reshape, stackalloc[] { x }, ne);
            int View2(int x, long ne0, long ne1, long nb1, long offset) =>
                b.Op(GraphOp.View, stackalloc[] { x }, stackalloc long[] { 2, ne0, ne1, 1, 1, nb1, ne1 * nb1, ne1 * nb1, offset });
            int Norm(int x) => b.Op(GraphOp.Norm, stackalloc[] { x }, default, stackalloc[] { eps });
            int Rms(int x, int weight) => Op2(GraphOp.Mul, b.Op(GraphOp.RmsNorm, stackalloc[] { x }, default, stackalloc[] { eps }), weight);
            int Concat(int a, int c, int axis) => b.Op(GraphOp.Concat, stackalloc[] { a, c }, stackalloc long[] { axis });
            int Permute(int x) => b.Op(GraphOp.Permute, stackalloc[] { x }, stackalloc long[] { 0, 2, 1, 3 });
            int W(WanWeight x) => Leaf(e, leaves, x);
            int Product(int factor, int x) => b.Op(GraphOp.MulMat, stackalloc[] { factor, x }, stackalloc long[] { PrecisionF32 });
            int Lin(WanLinear l, int x, WanLoraSet.Factors update = null)
            {
                int y = Op2(GraphOp.MulMat, W(l.Weight), x);
                WanWeight bias = VectorOf(l.Bias, lora);
                if (bias != null) y = Op2(GraphOp.Add, y, W(bias));
                if (update != null) y = Op2(GraphOp.Add, y, Product(W(update.Up), Product(W(update.Down), x)));
                return y;
            }
            WanLoraSet.Factors Global(string module) => lora?.Global(module);
            WanLoraSet.Factors In(int block, WanLoraSet.Projection p) => lora?.Block(block, p);

            // ---- inputs
            int xIn = e.InputF32(s.Tokens, w.InTok, seq);
            int ctxIn = e.InputF32(s.Context, WanLayout.TextDim, cl);
            int tsinIn = e.InputF32(s.TSin, WanLayout.FreqDim);
            int tsin0In = s0 > 0 ? e.InputF32(s.TSin0, WanLayout.FreqDim) : -1;
            int cosIn = e.InputF32(s.Cos, hd, seq);
            int sinIn = e.InputF32(s.Sin, hd, seq);
            // Each pair's angle once (a table row repeats it), contiguous [hd / 2, seq]: the tables the pair-rotary regions read.
            int PairAngles(int table) => Reshape(Op(GraphOp.Cont, b.Op(GraphOp.View, stackalloc[] { table },
                stackalloc long[] { 3, 1, hd / 2, seq, 1, 2 * F, hd * F, 0, 0 })), hd / 2, seq);
            int cosPairs = PairAngles(cosIn), sinPairs = PairAngles(sinIn);

            // ---- prelude: patch embedding (the pre-flattened conv3d), time and text embeddings
            int x = Lin(w.Patch, xIn, Global("patch_embedding"));
            (int E2d, int E0) TimeEmbed(int tsin)
            {
                int t = Lin(w.Time0, tsin, Global("time_embedding.0"));
                t = Op(GraphOp.Silu, t);
                t = Lin(w.Time2, t, Global("time_embedding.2"));                  // [dim]
                int e2d = Reshape(t, dim, 1);
                return (e2d, Lin(w.TimeProjection, Op(GraphOp.Silu, e2d), Global("time_projection.1")));   // [6 dim, 1]
            }
            var (e2dA, e0A) = TimeEmbed(tsinIn);
            var (e2dB, e0B) = s0 > 0 ? TimeEmbed(tsin0In) : (-1, -1);

            int SegRows(int t, long ne0, long from, long count) => View2(t, ne0, count, ne0 * F, from * ne0 * F);
            int SegModulate(int n, int shiftA, int scaleA, int shiftB, int scaleB)
            {
                if (s0 == 0) return Op2(GraphOp.Add, Op2(GraphOp.Add, n, Op2(GraphOp.Mul, n, scaleA)), shiftA);
                int nB = SegRows(n, dim, 0, s0), nA = SegRows(n, dim, s0, seq - s0);
                int yB = Op2(GraphOp.Add, Op2(GraphOp.Add, nB, Op2(GraphOp.Mul, nB, scaleB)), shiftB);
                int yA = Op2(GraphOp.Add, Op2(GraphOp.Add, nA, Op2(GraphOp.Mul, nA, scaleA)), shiftA);
                return Concat(yB, yA, 1);
            }
            int SegGate(int v, int gateA, int gateB)
            {
                if (s0 == 0) return Op2(GraphOp.Mul, v, gateA);
                int vB = SegRows(v, dim, 0, s0), vA = SegRows(v, dim, s0, seq - s0);
                return Concat(Op2(GraphOp.Mul, vB, gateB), Op2(GraphOp.Mul, vA, gateA), 1);
            }

            int txt = Lin(w.Text0, ctxIn, Global("text_embedding.0"));
            txt = Op(GraphOp.Gelu, txt);
            txt = Lin(w.Text2, txt, Global("text_embedding.2"));              // [dim, cl]

            // F16 keys and values where the backend copies into them, else F32 (the native graph's check).
            int Kv(int x3)
            {
                int p = Permute(x3);
                return b.Op(GraphOp.Cast, stackalloc[] { p }, stackalloc long[] { GraphFormat.F16 });
            }
            int Attention(int qa, int ka, int va, long nq, long nk)
            {
                if (FlashSupported(hd, nq, nk, heads))
                {
                    int fa = b.Op(GraphOp.FlashAttnExt, stackalloc[] { qa, ka, va }, stackalloc long[] { PrecisionF32 }, stackalloc[] { scale, 0f, 0f });
                    return Reshape(fa, dim, nq);
                }
                int kq = Op2(GraphOp.MulMat, ka, qa);                       // [nk, nq, heads]
                kq = b.Op(GraphOp.SoftMaxExt, stackalloc[] { kq }, ReadOnlySpan<long>.Empty, stackalloc[] { scale, 0f });
                int vt = Op(GraphOp.Cont, b.Op(GraphOp.Permute, stackalloc[] { va }, stackalloc long[] { 1, 0, 2, 3 }));
                int kqv = Op2(GraphOp.MulMat, vt, kq);                      // [hd, nq, heads]
                int merged = Op(GraphOp.Cont, Permute(kqv));                // [hd, heads, nq]
                return Reshape(merged, dim, nq);
            }

            long chunkRows = FfnChunkRows(w.Ff, seq);
            int Ffn(int y, int block)
            {
                WanBlock blk = w.Blocks[block];
                WanLoraSet.Factors u0 = In(block, WanLoraSet.Projection.Ffn0), u2 = In(block, WanLoraSet.Projection.Ffn2);
                int Once(int xs) => Lin(blk.Ffn2, Op(GraphOp.Gelu, Lin(blk.Ffn0, xs, u0)), u2);
                if (chunkRows >= seq) return Once(y);
                var parts = new List<int>();
                for (long t0 = 0; t0 < seq; t0 += chunkRows)
                {
                    long rows = Math.Min(chunkRows, seq - t0);
                    parts.Add(Once(View2(y, dim, rows, dim * F, t0 * dim * F)));
                }
                return ConcatAll(b, parts, 1);
            }

            // ---- blocks
            for (int l = 0; l < w.Layers; l++)
            {
                WanBlock blk = w.Blocks[l];
                int mod2d = Reshape(W(VectorOf(blk.Modulation, lora)), 6L * dim, 1);
                int eb = Op2(GraphOp.Add, e0A, mod2d);
                int ebB = s0 > 0 ? Op2(GraphOp.Add, e0B, mod2d) : -1;
                int Chunk(int e6, int k) => e6 < 0 ? -1 : View2(e6, dim, 1, 6L * dim * F, k * dim * F);

                // --- self-attention
                int n1 = Norm(x);
                int y = SegModulate(n1, Chunk(eb, 0), Chunk(eb, 1), Chunk(ebB, 0), Chunk(ebB, 1));
                int q = Rms(Lin(blk.SelfQ, y, In(l, WanLoraSet.Projection.SelfQ)), W(VectorOf(blk.SelfNormQ, lora)));
                int k = Rms(Lin(blk.SelfK, y, In(l, WanLoraSet.Projection.SelfK)), W(VectorOf(blk.SelfNormK, lora)));
                int v = Lin(blk.SelfV, y, In(l, WanLoraSet.Projection.SelfV));
                int q3 = GraphDitRegions.PairRotary(b, Reshape(q, hd, heads, seq), cosPairs, sinPairs, hd, heads, seq);
                int k3 = GraphDitRegions.PairRotary(b, Reshape(k, hd, heads, seq), cosPairs, sinPairs, hd, heads, seq);
                int qa = Op(GraphOp.Cont, Permute(q3));
                int attn = Attention(qa, Kv(k3), Kv(Reshape(v, hd, heads, seq)), seq, seq);
                attn = Lin(blk.SelfO, attn, In(l, WanLoraSet.Projection.SelfO));
                x = Op2(GraphOp.Add, x, SegGate(attn, Chunk(eb, 2), Chunk(ebB, 2)));

                // --- cross-attention (affine layer norm, no gate)
                int n3 = Norm(x);
                n3 = Op2(GraphOp.Add, Op2(GraphOp.Mul, n3, W(VectorOf(blk.Norm3W, lora))), W(VectorOf(blk.Norm3B, lora)));
                int xq = Rms(Lin(blk.CrossQ, n3, In(l, WanLoraSet.Projection.CrossQ)), W(VectorOf(blk.CrossNormQ, lora)));
                int xk = Rms(Lin(blk.CrossK, txt, In(l, WanLoraSet.Projection.CrossK)), W(VectorOf(blk.CrossNormK, lora)));
                int xv = Lin(blk.CrossV, txt, In(l, WanLoraSet.Projection.CrossV));
                int xqa = Op(GraphOp.Cont, Permute(Reshape(xq, hd, heads, seq)));
                int xattn = Attention(xqa, Kv(Reshape(xk, hd, heads, cl)), Kv(Reshape(xv, hd, heads, cl)), seq, cl);
                x = Op2(GraphOp.Add, x, Lin(blk.CrossO, xattn, In(l, WanLoraSet.Projection.CrossO)));

                // --- feed-forward
                int n2 = Norm(x);
                int ym = SegModulate(n2, Chunk(eb, 3), Chunk(eb, 4), Chunk(ebB, 3), Chunk(ebB, 4));
                x = Op2(GraphOp.Add, x, SegGate(Ffn(ym, l), Chunk(eb, 5), Chunk(ebB, 5)));
            }

            // ---- head: es = head_mod [2, dim] + e; x = norm(x) (1 + es[1]) + es[0]
            int hm = Reshape(W(VectorOf(w.HeadModulation, lora)), dim, 2);
            (int Shift, int Scale) HeadChunks(int eSeg)
            {
                int he = Op2(GraphOp.Add, hm, eSeg);
                return (View2(he, dim, 1, dim * F, 0), View2(he, dim, 1, dim * F, dim * F));
            }
            var (hShift, hScale) = HeadChunks(e2dA);
            var (hShiftB, hScaleB) = s0 > 0 ? HeadChunks(e2dB) : (-1, -1);
            int hn = SegModulate(Norm(x), hShift, hScale, hShiftB, hScaleB);
            int output = Lin(w.Head, hn, Global("head.head"));               // [OutTok, seq]
            e.Output(output, (long)w.OutTok * seq);
        }

        /// <summary>Rows of the feed-forward's token chunk: its [ff, rows] F32 intermediate stays under
        /// <see cref="FfnChunkBytes"/>; <paramref name="seq"/> (one chunk) where the whole one fits.</summary>
        internal static long FfnChunkRows(int ff, int seq)
        {
            long perToken = (long)ff * sizeof(float);
            long rows = FfnChunkBytes / Math.Max(1, perToken);
            return rows <= 0 || rows >= seq ? seq : rows;
        }

        /// <summary>Concatenate <paramref name="parts"/> along <paramref name="axis"/> as a balanced tree (the native graph's
        /// wan_concat_all): each level joins neighbours in order, so the result is the plain chain's, with fewer copies.</summary>
        private static int ConcatAll(GraphProgramBuilder b, List<int> parts, int axis)
        {
            var next = new List<int>();
            while (parts.Count > 1)
            {
                next.Clear();
                int i = 0;
                for (; i + 1 < parts.Count; i += 2) next.Add(b.Op(GraphOp.Concat, [parts[i], parts[i + 1]], [axis]));
                if (i < parts.Count) next.Add(parts[i]);
                (parts, next) = (next, parts);
            }
            return parts[0];
        }

        /// <summary>Whether the GGML backend runs a flash attention of these shapes with F16 keys and values (ggml's supports_op,
        /// which the native graph asked of its node); a tensor executor always takes it.</summary>
        private bool FlashSupported(long hd, long nq, long nk, long heads)
        {
            if (_executor is not GgmlGraphExecutor ggml) return true;
            var key = (hd, nq, nk, (int)heads);
            lock (_flashSupport)
            {
                if (!_flashSupport.TryGetValue(key, out bool supported))
                    _flashSupport[key] = supported = ggml.SupportsFlashAttention(hd, nq, nk, heads, GraphFormat.F16, 0, 0, (int)PrecisionF32);
                return supported;
            }
        }

        // ---------------------------------------------------------------- the tensor executors' program

        /// <summary>
        /// The retired direct DiT's op order (WanDirectDiT.Predict) on a tensor executor: every product a direct product (the
        /// resident one on CUDA, the managed one on the CPU) with its bias added after it, the norms as row-norm regions (the
        /// q/k RMS norms with their gains, the cross-attention's affine layer norm), the AdaLN as the layer-norm form of the
        /// modulation region and the gated residuals as gated-residual regions (each segment's rows on the direct kernels), and
        /// both attentions as pair-rotary attention regions (the rotary in place, then the direct engines' attention). The
        /// feed-forward runs whole, as the direct DiT ran it.
        /// </summary>
        private void EmitDirect(GraphEmitter e, StepValues s)
        {
            GraphProgramBuilder b = e.Builder;
            WanDenoiserWeights w = _w;
            WanLoraSet.Bound lora = s.Lora;
            var leaves = new Leaves();
            int dim = w.Dim, heads = w.Heads, hd = WanLayout.HeadDim, seq = s.Seq, cl = WanLayout.TextLen;
            float eps = WanLayout.Eps, scale = 1.0f / MathF.Sqrt(hd);
            int s0 = s.Seq0;
            // A diffusion transformer's wide step: the executor serves its regions on the direct engines' kernels.
            e.MarkWideTokenProducts();

            int Op(GraphOp op, int a) => b.Op(op, stackalloc[] { a });
            int Op2(GraphOp op, int a, int c) => b.Op(op, a, c);
            int Reshape(int x, params long[] ne) => b.Op(GraphOp.Reshape, stackalloc[] { x }, ne);
            int W(WanWeight x) => Leaf(e, leaves, x);
            int Lin(WanLinear l, int x, long rows, WanLoraSet.Factors update = null)
            {
                WanWeight bias = VectorOf(l.Bias, lora);
                if (update != null)
                    return GraphDitRegions.LoraLinear(b, x, W(l.Weight), new[] { new GraphDitRegions.LoraPart(0, W(update.Down), W(update.Up)) },
                        l.Weight.Ne1, 0, rows, null, bias != null ? W(bias) : -1);
                int y = Op2(GraphOp.MulMat, W(l.Weight), x);
                return bias != null ? Op2(GraphOp.Add, y, W(bias)) : y;
            }
            WanLoraSet.Factors Global(string module) => lora?.Global(module);
            WanLoraSet.Factors In(int block, WanLoraSet.Projection p) => lora?.Block(block, p);

            // ---- inputs
            int xIn = s.TokensT != null ? e.Input(s.TokensT, w.InTok, seq) : e.InputF32(s.Tokens, w.InTok, seq);
            int ctxIn = s.ContextT != null ? e.Input(s.ContextT, WanLayout.TextDim, cl) : e.InputF32(s.Context, WanLayout.TextDim, cl);
            int tsinIn = e.InputF32(s.TSin, WanLayout.FreqDim, 1);
            int tsin0In = s0 > 0 ? e.InputF32(s.TSin0, WanLayout.FreqDim, 1) : -1;
            int cosIn = s.CosT != null ? e.Input(s.CosT, hd, seq) : e.InputF32(s.Cos, hd, seq);
            int sinIn = s.SinT != null ? e.Input(s.SinT, hd, seq) : e.InputF32(s.Sin, hd, seq);
            // The segments the modulation reads: one timestep, or the first frame's tokens at the second one, whose columns come
            // first in the modulation (columns 0-5 of a block's, 0-1 of the head's) and the rest's after them.
            GraphSegment[] segments = s0 > 0
                ? new[] { new GraphSegment(0, s0, 0), new GraphSegment(s0, seq, 6) }
                : new[] { new GraphSegment(0, seq, 0) };
            GraphSegment[] headSegments = s0 > 0
                ? new[] { new GraphSegment(0, s0, 0), new GraphSegment(s0, seq, 2) }
                : new[] { new GraphSegment(0, seq, 0) };
            int table = e.InputI32(GraphDitRegions.SegmentTable(segments), 3, segments.Length);
            int headTable = e.InputI32(GraphDitRegions.SegmentTable(headSegments), 3, headSegments.Length);

            // ---- prelude
            int x = Lin(w.Patch, xIn, seq, Global("patch_embedding"));
            (int E2d, int E0) TimeEmbed(int tsin)
            {
                int t = Op(GraphOp.Silu, Lin(w.Time0, tsin, 1, Global("time_embedding.0")));
                int e2d = Lin(w.Time2, t, 1, Global("time_embedding.2"));                                  // [dim, 1]
                return (e2d, Lin(w.TimeProjection, Op(GraphOp.Silu, e2d), 1, Global("time_projection.1")));  // [6 dim, 1]
            }
            var (e2dA, e0A) = TimeEmbed(tsinIn);
            var (e2dB, e0B) = s0 > 0 ? TimeEmbed(tsin0In) : (-1, -1);

            int txt = Lin(w.Text2, Op(GraphOp.Gelu, Lin(w.Text0, ctxIn, cl, Global("text_embedding.0"))), cl, Global("text_embedding.2"));

            for (int l = 0; l < w.Layers; l++)
            {
                WanBlock blk = w.Blocks[l];
                // The block's modulation: [dim, 6] a timestep, the second timestep's (if any) first, as the segment table reads.
                int mod = Reshape(W(VectorOf(blk.Modulation, lora)), 6L * dim, 1);
                int eb = Op2(GraphOp.Add, e0A, mod);
                int mods = s0 > 0 ? b.Op(GraphOp.Concat, [Op2(GraphOp.Add, e0B, mod), eb], [1]) : eb;
                mods = Reshape(mods, dim, 6L * (s0 > 0 ? 2 : 1));

                // --- self-attention
                int y = GraphDitRegions.LayerNormModulate(b, x, mods, table, segments, dim, 0, 1, eps);
                int q = GraphDitRegions.RowNorm(b, Lin(blk.SelfQ, y, seq, In(l, WanLoraSet.Projection.SelfQ)), W(VectorOf(blk.SelfNormQ, lora)), layer: false, eps);
                int k = GraphDitRegions.RowNorm(b, Lin(blk.SelfK, y, seq, In(l, WanLoraSet.Projection.SelfK)), W(VectorOf(blk.SelfNormK, lora)), layer: false, eps);
                int v = Lin(blk.SelfV, y, seq, In(l, WanLoraSet.Projection.SelfV));
                int attn = GraphDitRegions.PairRotaryAttention(b, q, k, v, cosIn, sinIn, hd, heads, seq, seq, scale, rotate: true);
                int o = Lin(blk.SelfO, attn, seq, In(l, WanLoraSet.Projection.SelfO));
                x = GraphDitRegions.GatedResidual(b, x, o, -1, -1, mods, table, segments, dim, 2);

                // --- cross-attention
                int n3 = GraphDitRegions.RowNorm(b, x, W(VectorOf(blk.Norm3W, lora)), layer: true, eps, W(VectorOf(blk.Norm3B, lora)));
                int xq = GraphDitRegions.RowNorm(b, Lin(blk.CrossQ, n3, seq, In(l, WanLoraSet.Projection.CrossQ)), W(VectorOf(blk.CrossNormQ, lora)), layer: false, eps);
                int xk = GraphDitRegions.RowNorm(b, Lin(blk.CrossK, txt, cl, In(l, WanLoraSet.Projection.CrossK)), W(VectorOf(blk.CrossNormK, lora)), layer: false, eps);
                int xv = Lin(blk.CrossV, txt, cl, In(l, WanLoraSet.Projection.CrossV));
                int xattn = GraphDitRegions.PairRotaryAttention(b, xq, xk, xv, -1, -1, hd, heads, seq, cl, scale, rotate: false);
                x = Op2(GraphOp.Add, x, Lin(blk.CrossO, xattn, seq, In(l, WanLoraSet.Projection.CrossO)));

                // --- feed-forward
                int ym = GraphDitRegions.LayerNormModulate(b, x, mods, table, segments, dim, 3, 4, eps);
                int h = Op(GraphOp.Gelu, Lin(blk.Ffn0, ym, seq, In(l, WanLoraSet.Projection.Ffn0)));
                int mlp = Lin(blk.Ffn2, h, seq, In(l, WanLoraSet.Projection.Ffn2));
                x = GraphDitRegions.GatedResidual(b, x, mlp, -1, -1, mods, table, segments, dim, 5);
            }

            // ---- head: [shift | scale] = head_mod + e a timestep (the second's first), then the modulated norm and the projection
            int hm = Reshape(W(VectorOf(w.HeadModulation, lora)), dim, 2);
            int headMods = Op2(GraphOp.Add, hm, e2dA);
            if (s0 > 0) headMods = b.Op(GraphOp.Concat, stackalloc[] { Op2(GraphOp.Add, hm, e2dB), headMods }, stackalloc long[] { 1 });
            int hn = GraphDitRegions.LayerNormModulate(b, x, headMods, headTable, headSegments, dim, 0, 1, eps);
            int output = Lin(w.Head, hn, seq, Global("head.head"));
            e.Output(output, (long)w.OutTok * seq);
        }
    }
}
