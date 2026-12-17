// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    public abstract partial class StandardDecoderModel
    {
        /// <summary>
        /// Sinkhorn hyper-connections, DeepSeek-V4's mHC recipe, as the families that carry it build their blocks with it
        /// (DeepSeek V4.1; GLM-5.3 Flash, docs/design/glm53flash-unified.md G4). The residual is <see cref="Streams"/> copies of the
        /// hidden row ([hc·n, rows], stream c at elements [c·n, (c+1)·n)). A site (a block's input; its weights <c>hc_*_fn</c>,
        /// <c>hc_*_scale</c> (three values) and <c>hc_*_base</c>) reads <c>mixes = fn · rms(streams)</c> ([(2 + hc) hc, rows], an
        /// unweighted RMS over the whole row), its pre gate <c>sigmoid(mixes[0..hc) s0 + b) + eps</c>, its post gate
        /// <c>2 sigmoid(mixes[hc..2hc) s1 + b)</c> and the Sinkhorn-normalized stream mix (<see cref="GraphOp.HcComb"/>). The streams
        /// collapse into the block's input by a gate (<see cref="GraphOp.HcPre"/>) and the block's output joins them as
        /// <c>out · post + comb · streams</c> (<see cref="GraphOp.HcPost"/>). Each step emits the same ops in the same order for every
        /// family, so a family's program does not depend on which family emits it. The family decides which gate collapses a block
        /// (its own, or the block before's: V4.1's delayed gate) and what the head reads (a learned mixer, the delayed gate, or the
        /// streams' mean, <see cref="Mean"/>).
        /// </summary>
        protected sealed class SinkhornHyperConnections
        {
            private readonly StandardDecoderModel _m;
            /// <summary>The sites' scales on the host: they are ops' scalars (<see cref="SetScales"/>).</summary>
            private readonly Dictionary<string, float[]> _scales = new(StringComparer.Ordinal);
            /// <summary>A site's pre and post gate scales as a column ([hc] of scale[0], [hc] of scale[1]), made once.</summary>
            private readonly Dictionary<string, float[]> _gateScales = new(StringComparer.Ordinal);

            /// <param name="model">The model whose hidden width and RMS epsilon the mixes read (at emission).</param>
            /// <param name="streams">The streams (<c>hyper_connection.count</c>), 2 or more.</param>
            /// <param name="sinkhornIterations">The stream mix's normalization rounds (<c>hyper_connection.sinkhorn_iterations</c>).</param>
            /// <param name="epsilon">The gates' and the mix's epsilon (<c>hyper_connection.epsilon</c>).</param>
            public SinkhornHyperConnections(StandardDecoderModel model, int streams, int sinkhornIterations, float epsilon)
            {
                _m = model ?? throw new ArgumentNullException(nameof(model));
                if (streams < 2) throw new ArgumentOutOfRangeException(nameof(streams), streams, "Hyper-connections need 2 or more streams.");
                if (sinkhornIterations < 0) throw new ArgumentOutOfRangeException(nameof(sinkhornIterations), sinkhornIterations, "A negative Sinkhorn count.");
                Streams = streams;
                SinkhornIterations = sinkhornIterations;
                Epsilon = epsilon;
            }

            public int Streams { get; }
            public int SinkhornIterations { get; }
            public float Epsilon { get; }

            /// <summary>The width of the residual: the streams times the hidden width.</summary>
            public int Width => Streams * _m.Config.HiddenSize;

            /// <summary>A site's three scales (<c>hc_*_scale</c>, read at load; the first two are the gates' scalars).</summary>
            public void SetScales(string scaleWeight, float[] values)
            {
                if (values == null || values.Length < 3)
                    throw new NotSupportedException($"{_m.Config.Architecture}: {scaleWeight} holds {values?.Length ?? 0} values, not 3.");
                _scales[scaleWeight] = values;
                _gateScales.Remove(scaleWeight);
            }

            /// <summary>The residual of a row: <see cref="Streams"/> copies of <paramref name="embedded"/> [n, rows].</summary>
            public int Replicate(GraphStep step, int embedded)
            {
                int stream = embedded;
                Span<int> pair = stackalloc int[2];
                ReadOnlySpan<long> axis0 = stackalloc long[] { 0 };
                for (int c = 1; c < Streams; c++)
                {
                    pair[0] = stream;
                    pair[1] = embedded;
                    stream = step.Op(GraphOp.Concat, pair, axis0);
                }
                return stream;
            }

            /// <summary><paramref name="fn"/> · rms(streams) (a weightless RMS norm over the whole [hc·n] row, at the model's
            /// epsilon).</summary>
            public int Mixes(GraphStep step, int stream, string fn)
            {
                int flat = step.Op(GraphOp.RmsNorm, stackalloc[] { step.Cont(stream) }, default, stackalloc[] { _m.Config.Eps });
                return step.MatMul(fn, flat);
            }

            /// <summary>A site's gates from the streams entering it: the pre gate [hc, rows], the post gate [hc, rows] and the
            /// stream mix [hc (dst), hc (src), rows].</summary>
            public (int Pre, int Post, int Comb) Gates(GraphStep step, int stream, string fn, string scaleWeight, string baseWeight)
            {
                int rows = step.Rows, hc = Streams;
                int mixes = Mixes(step, stream, fn);                                                      // [(2 + hc) hc, rows]
                int baseW = step.Weight(baseWeight);
                const long f = sizeof(float);
                long width = (2 + hc) * hc;
                // The pre and post gates' logits (mixes [0, hc) and [hc, 2 hc)) together: each column times its gate's scale (the
                // same product as scaling each gate alone), its base added, one sigmoid; then pre = sigmoid + eps, post = 2 sigmoid.
                if (!_gateScales.TryGetValue(scaleWeight, out float[] gateScales))
                {
                    if (!_scales.TryGetValue(scaleWeight, out float[] scale))
                        throw new InvalidOperationException($"{_m.Config.Architecture}: no host scales for {scaleWeight} (SetScales at load).");
                    gateScales = new float[2 * hc];
                    for (int i = 0; i < hc; i++) { gateScales[i] = scale[0]; gateScales[hc + i] = scale[1]; }
                    _gateScales[scaleWeight] = gateScales;
                }
                int gates = step.Op(GraphOp.Mul, step.View2(mixes, 2 * hc, rows, width * f, 0), step.ConstantInputF32(gateScales, 2 * hc, 1));
                gates = step.Op(GraphOp.Sigmoid, step.Op(GraphOp.Add, gates, step.View2(baseW, 2 * hc, 1, 2 * hc * f, 0)));   // [2 hc, rows]
                int pre = step.Op(GraphOp.ScaleBias, stackalloc[] { step.View2(gates, hc, rows, 2 * hc * f, 0) }, default, stackalloc[] { 1f, Epsilon });
                int post = step.Op(GraphOp.Scale, stackalloc[] { step.View2(gates, hc, rows, 2 * hc * f, hc * f) }, default, stackalloc[] { 2f });
                int comb = step.EmitHcComb(mixes, step.Weight(scaleWeight), baseW, SinkhornIterations, Epsilon);   // [hc, hc, rows]
                return (pre, post, comb);
            }

            /// <summary>The streams summed with the weights <paramref name="weights"/> [hc, rows] (a pre gate, or any [hc, rows]
            /// collapse): [n, rows].</summary>
            public int Collapse(GraphStep step, int stream, int weights)
                => step.EmitHcPre(step.Reshape(step.Cont(stream), _m.Config.HiddenSize, Streams, step.Rows), weights);

            /// <summary>The streams after a block: <paramref name="output"/> [n, rows] · post + comb · streams, as the residual
            /// [hc·n, rows].</summary>
            public int Write(GraphStep step, int stream, int output, int post, int comb)
            {
                int rows = step.Rows;
                long n = _m.Config.HiddenSize;
                int mixed = step.EmitHcPost(step.Cont(output), step.Reshape(step.Cont(stream), n, Streams, rows), post, comb);
                return step.Reshape(mixed, Streams * n, rows);
            }

            /// <summary>The streams' unweighted mean [n, rows] (the streams added in order, then scaled by 1/hc): GLM-5.3 Flash's
            /// head, DeepSeek V4.1's captured rows.</summary>
            public int Mean(GraphStep step, int stream)
            {
                int rows = step.Rows;
                long n = _m.Config.HiddenSize;
                const long f = sizeof(float);
                int flat = step.Cont(stream);
                int sum = -1;
                for (int c = 0; c < Streams; c++)
                {
                    int part = step.Cont(step.View2(flat, n, rows, Streams * n * f, c * n * f));
                    sum = sum < 0 ? part : step.Op(GraphOp.Add, sum, part);
                }
                return step.Op(GraphOp.Scale, stackalloc[] { sum }, default, stackalloc[] { 1f / Streams });
            }
        }
    }
}
