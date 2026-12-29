// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
// The interpreter passes null result tensors to Ops (the op registry allocates the result), which
// Ops' signatures do not annotate; nullable analysis is off for this file.
#nullable disable
using System;
using System.Collections.Generic;
using System.Numerics.Tensors;

namespace TensorSharp.Graph
{
    /// <summary>
    /// The ops non-decoder networks (vision towers, audio encoders, small speech decoders) add to the interpreter:
    /// ggml_norm, the exact GELU, Snake, a depthwise 2-D convolution and ggml's VISION 2-D rotary. Each has a reference here
    /// built from the backend's generic ops (the direct CUDA executor runs these, PTX unchanged); a backend with a
    /// kernel of its own overrides it.
    /// </summary>
    public abstract partial class TensorGraphExecutor
    {
        /// <summary>GGML_ROPE_TYPE_VISION.</summary>
        private const int RopeTypeVision = 24;

        // Abramowitz and Stegun 7.1.26: erf(z) = 1 - (a1 t + ... + a5 t^5) exp(-z^2), t = 1 / (1 + p z), z >= 0, |error|
        // below 1.5e-7 (ggml-metal's erf_approx).
        private const float ErfP = 0.3275911f, ErfA1 = 0.254829592f, ErfA2 = -0.284496736f, ErfA3 = 1.421413741f,
            ErfA4 = -1.453152027f, ErfA5 = 1.061405429f;

        /// <summary>ggml_norm over x's innermost rows.</summary>
        private Tensor LayerNormRows(Tensor x0, float eps, RunState run)
        {
            Tensor x = Contig(x0, run);
            long cols = x.Sizes[^1], rows = x.ElementCount() / cols;
            using Tensor rows2 = x.View(rows, cols);
            using Tensor normed = NormRows(rows2, eps);
            return normed.View(x.Sizes);
        }

        /// <summary>
        /// ggml_group_norm: x [ne0, ne1, ne2, ne3] normalized, each ne3 slice apart, over each of <paramref name="groups"/> runs
        /// of ne2 / groups channels, unweighted ((x - mean) / sqrt(var + eps)). A group's ne0 ne1 ne2 / groups values are
        /// contiguous, so it is the layer norm of a row that long.
        /// </summary>
        private Tensor GroupNormRows(Tensor x0, long groups, float eps, RunState run)
        {
            Tensor x = Contig(x0, run);
            long[] ne = Ne(x);
            if (groups <= 0 || ne[2] % groups != 0)
                throw new NotSupportedException($"group_norm of {ne[2]} channels in {groups} groups (whole groups only)");
            long cols = ne[0] * ne[1] * (ne[2] / groups), rows = x.ElementCount() / cols;
            using Tensor rows2 = x.View(rows, cols);
            using Tensor normed = NormRows(rows2, eps);
            return normed.View(x.Sizes);
        }

        /// <summary>ggml_norm of the rows of <paramref name="x"/> ([rows, cols], contiguous F32): (x - mean) / sqrt(var + eps),
        /// var the rows' mean squared deviation. Default: the centred rows' RMS norm (the same quotient).</summary>
        protected virtual Tensor NormRows(Tensor x, float eps)
        {
            long rows = x.Sizes[0], cols = x.Sizes[1];
            var scratch = new RunState();
            try
            {
                Tensor sum = scratch.Keep(SumRows(x));
                Tensor mean = scratch.Keep(Ops.Mul(null, sum, 1f / cols));
                Tensor column = scratch.Keep(mean.View(rows, 1));
                Tensor centred = scratch.Keep(Binary(x, column, scratch, (r, a, b) => Ops.Sub(r, a, b), GraphOp.Sub));
                return Ops.RMSNorm(null, centred, null, null, eps);
            }
            finally
            {
                foreach (Tensor t in scratch.Owned) t.Dispose();
                foreach (Tensor t in scratch.Lasting) t.Dispose();
            }
        }

        /// <summary>
        /// 0.5 x (1 + erf(x / sqrt 2)) of a contiguous F32 tensor. Default: erf by Abramowitz and Stegun 7.1.26 in the
        /// backend's elementwise ops, folded as 0.5 (x + |x| (1 - P(t) exp(-x^2 / 2))) with t = 1 / (1 + p |x| / sqrt 2).
        /// </summary>
        protected virtual Tensor GeluErf(Tensor x)
        {
            using Tensor ax = Ops.Abs(null, x);
            using Tensor den = Ops.Mul(null, ax, ErfP / MathF.Sqrt(2f));
            Ops.Add(den, den, 1f);
            using Tensor t = Ops.Div(null, 1f, den);
            using Tensor poly = Ops.Mul(null, t, ErfA5);
            foreach (float a in new[] { ErfA4, ErfA3, ErfA2, ErfA1 })
            {
                Ops.Add(poly, poly, a);
                Ops.Mul(poly, poly, t);
            }
            using Tensor e = Ops.Mul(null, x, x);
            Ops.Mul(e, e, -0.5f);
            Ops.Exp(e, e);
            Ops.Mul(poly, poly, e);
            Ops.Mul(poly, poly, ax);
            Tensor r = Ops.Add(null, x, ax);
            Ops.Sub(r, r, poly);
            Ops.Mul(r, r, 0.5f);
            return r;
        }

        /// <summary>
        /// <see cref="GraphOp.Snake"/>, x + b sin(a x)^2, of contiguous F32 tensors: <paramref name="alpha"/> and
        /// <paramref name="inverseBeta"/> (of one shape) repeat over <paramref name="x"/> along each axis. Default: on the host.
        /// </summary>
        protected virtual unsafe Tensor Snake(Tensor x, Tensor alpha, Tensor inverseBeta, RunState run)
        {
            long[] nx = Ne(x), na = Ne(alpha);
            CheckSnake(nx, na, Ne(inverseBeta));
            float[] xv = HostFloats(x, run), av = HostFloats(alpha, run), bv = HostFloats(inverseBeta, run);
            var yv = new float[xv.Length];
            fixed (float* xp = xv, ap = av, bp = bv, yp = yv) SnakeRows(xp, nx, ap, bp, na, yp);
            var tensor = new Tensor(Allocator, DType.Float32, x.Sizes);
            tensor.SetElementsAsFloat(yv);
            return tensor;
        }

        /// <summary>Refuses parameters that do not repeat over x.</summary>
        protected static void CheckSnake(long[] x, long[] alpha, long[] inverseBeta)
        {
            for (int i = 0; i < 4; i++)
                if ((alpha[i] != 1 && alpha[i] != x[i]) || inverseBeta[i] != alpha[i])
                    throw new NotSupportedException(
                        $"Snake: x [{string.Join(",", x)}] with alpha [{string.Join(",", alpha)}] and inverse beta [{string.Join(",", inverseBeta)}]");
        }

        /// <summary>y = x + b sin(a x)^2 over contiguous rows, the parameters' extents <paramref name="na"/> 1 or x's.</summary>
        protected static unsafe void SnakeRows(float* x, long[] nx, float* a, float* b, long[] na, float* y)
        {
            const int Span = 1024;
            long cols = nx[0], count = cols * nx[1] * nx[2] * nx[3];
            // Whole rows of channels, or spans of a long row of samples.
            long chunk = Math.Max(1, (1L << 14) / Span) * Span, chunks = (count + chunk - 1) / chunk;
            long xa = (long)x, aa = (long)a, ba = (long)b, ya = (long)y;

            void Chunk(long index)
            {
                Span<float> t = stackalloc float[Span];
                for (long at = index * chunk, end = Math.Min(count, (index + 1) * chunk); at < end;)
                {
                    long row = at / cols, col = at % cols;
                    int n = (int)Math.Min(Span, Math.Min(cols - col, end - at));
                    long i1 = row % nx[1], i2 = row / nx[1] % nx[2], i3 = row / (nx[1] * nx[2]);
                    long parameters = na[0] * (i1 % na[1] + na[1] * (i2 % na[2] + na[2] * (i3 % na[3])));
                    var xs = new ReadOnlySpan<float>((float*)xa + at, n);
                    var ys = new Span<float>((float*)ya + at, n);
                    Span<float> s = t[..n];
                    float* ap = (float*)aa + parameters, bp = (float*)ba + parameters;
                    if (na[0] == 1) TensorPrimitives.Multiply(xs, ap[0], s);
                    else TensorPrimitives.Multiply(xs, new ReadOnlySpan<float>(ap + col, n), s);
                    TensorPrimitives.Sin(s, s);
                    TensorPrimitives.Multiply(s, s, s);
                    if (na[0] == 1) TensorPrimitives.MultiplyAdd(s, bp[0], xs, ys);
                    else TensorPrimitives.MultiplyAdd(s, new ReadOnlySpan<float>(bp + col, n), xs, ys);
                    at += n;
                }
            }

            if (chunks > 1) System.Threading.Tasks.Parallel.For(0L, chunks, Chunk);
            else if (chunks == 1) Chunk(0);
        }

        /// <summary>ggml_pad: <paramref name="x"/> with Ip[i] zeros after its extent along ne[i] (keys padded to their mask).</summary>
        private Tensor PadNode(Tensor x, GraphNode n, RunState run)
        {
            long Ip(int i) => n.Ip != null && n.Ip.Length > i ? n.Ip[i] : 0;
            // An axis past the tensor's own has one element (a node [1, heads, 1, 1] is a 2-dimensional tensor here).
            int given = x.DimensionCount, dims = given;
            for (int i = given; i < 4; i++)
                if (Ip(i) != 0) dims = i + 1;
            int extra = dims - given;
            var sizes = new long[dims];
            bool any = false;
            for (int d = 0; d < dims; d++)
            {
                long pad = Ip(dims - 1 - d);
                if (pad < 0) throw new NotSupportedException("negative padding");
                any |= pad > 0;
                sizes[d] = (d < extra ? 1 : x.Sizes[d - extra]) + pad;
            }
            var result = new Tensor(Allocator, x.ElementType, sizes);
            Ops.Fill(result, 0f);
            if (!any)
            {
                Ops.Copy(result, x);
                return result;
            }
            Tensor inner = result;
            var narrowed = new List<Tensor>();
            for (int d = 0; d < extra; d++)
            {
                inner = inner.Select(0, 0);
                narrowed.Add(inner);
            }
            for (int d = 0; d < given; d++)
                if (sizes[extra + d] != x.Sizes[d])
                {
                    inner = inner.Narrow(d, 0, x.Sizes[d]);
                    narrowed.Add(inner);
                }
            Ops.Copy(inner, x);
            foreach (Tensor t in narrowed) t.Dispose();
            return result;
        }

        private Tensor DepthwiseConv2dNode(Tensor x, Tensor kernel, GraphNode n, RunState run)
        {
            long[] nx = Ne(x), nk = Ne(kernel);
            long c = nx[0], w = nx[1], h = nx[2], b = nx[3], kw = nk[0], kh = nk[1];
            if (nk[0] * nk[1] * nk[2] * nk[3] != kw * kh * c || kw < 1 || kh < 1)
                throw new NotSupportedException($"a depthwise kernel [{string.Join(",", nk)}] over {c} channels (it holds KW x KH values a channel)");
            int Ip(int i, int fallback) => n.Ip != null && n.Ip.Length > i ? checked((int)n.Ip[i]) : fallback;
            int s0 = Ip(0, 1), s1 = Ip(1, 1), p0 = Ip(2, 0), p1 = Ip(3, 0), d0 = Ip(4, 1), d1 = Ip(5, 1);
            if (s0 < 1 || s1 < 1 || d0 < 1 || d1 < 1 || p0 < 0 || p1 < 0)
                throw new NotSupportedException($"depthwise conv stride ({s0}, {s1}), padding ({p0}, {p1}), dilation ({d0}, {d1})");
            if (w + 2L * p0 - (long)d0 * (kw - 1) - 1 < 0 || h + 2L * p1 - (long)d1 * (kh - 1) - 1 < 0)
                throw new NotSupportedException($"a {kw}x{kh} depthwise kernel over a {w}x{h} input padded ({p0}, {p1})");
            Tensor x4 = run.Keep(Contig(x, run).View(b, h, w, c));
            Tensor k3 = run.Keep(Contig(F32(kernel, run.Owned), run).View(c, kh, kw));
            return DepthwiseConv2d(x4, k3, s0, s1, p0, p1, d0, d1);
        }

        /// <summary>
        /// <see cref="GraphOp.DepthwiseConv2d"/>: x [N, H, W, C] and the kernel [C, KH, KW] (both contiguous F32), stride,
        /// padding and dilation along W (0) and H (1); returns [N, OH, OW, C]. Default: the zero-padded input's strided tap
        /// views, each times its taps' channel vector, summed in (ky, kx) order.
        /// </summary>
        protected virtual Tensor DepthwiseConv2d(Tensor x, Tensor kernel, int s0, int s1, int p0, int p1, int d0, int d1)
        {
            long b = x.Sizes[0], h = x.Sizes[1], w = x.Sizes[2], c = x.Sizes[3], kh = kernel.Sizes[1], kw = kernel.Sizes[2];
            long oh = (h + 2L * p1 - d1 * (kh - 1) - 1) / s1 + 1, ow = (w + 2L * p0 - d0 * (kw - 1) - 1) / s0 + 1;
            var scratch = new RunState();
            Tensor acc = null;
            try
            {
                Tensor padded = x;
                if (p0 > 0 || p1 > 0)
                {
                    padded = scratch.Keep(new Tensor(Allocator, DType.Float32, b, h + 2L * p1, w + 2L * p0, c));
                    Ops.Fill(padded, 0f);
                    using Tensor band = padded.Narrow(1, p1, h);
                    using Tensor inner = band.Narrow(2, p0, w);
                    CopyInto(inner, x);
                }
                // The taps channels innermost: tap (ky, kx) is a contiguous [C] vector.
                using Tensor permuted = kernel.Permute(1, 2, 0);
                Tensor taps = scratch.Keep(Contiguous(permuted));
                long[] strides = { padded.Strides[0], s1 * padded.Strides[1], s0 * padded.Strides[2], padded.Strides[3] };
                for (long ky = 0; ky < kh; ky++)
                {
                    for (long kx = 0; kx < kw; kx++)
                    {
                        using Tensor tap = new Tensor(new[] { b, oh, ow, c }, strides, padded.Storage,
                            padded.StorageOffset + ky * d1 * padded.Strides[1] + kx * d0 * padded.Strides[2]);
                        using Tensor vector = new Tensor(new[] { 1L, 1L, 1L, c }, new[] { c, c, c, 1L }, taps.Storage,
                            taps.StorageOffset + (ky * kw + kx) * c);
                        Tensor product = Binary(tap, vector, scratch, (r, l, m) => Ops.Mul(r, l, m), GraphOp.Mul);
                        if (acc == null)
                        {
                            acc = product;
                            continue;
                        }
                        Ops.Add(acc, acc, product);
                        product.Dispose();
                    }
                }
                Tensor result = acc;
                acc = null;
                return result;
            }
            finally
            {
                acc?.Dispose();
                foreach (Tensor t in scratch.Owned) t.Dispose();
                foreach (Tensor t in scratch.Lasting) t.Dispose();
            }
        }

        /// <summary>The executor's vision rotary tables (<see cref="VisionRotaryTables"/>).</summary>
        protected VisionRotaryTables VisionRotaryCache { get; } = new();

        /// <summary>
        /// Tables a vision rotary turns its rows by, made once for a set of positions and parameters and kept across runs (the
        /// next image of a size turns by the same): the last 8, by content. A run takes references of its own
        /// (<see cref="RunState.KeepLasting"/>), so an entry dropped while a run reads it stays until that run ends.
        /// </summary>
        protected sealed class VisionRotaryTables
        {
            private const int Capacity = 8;
            private readonly LinkedList<(int[] Pos, int Tokens, long Shape, long Sections, long Factors, Tensor A, Tensor B)> _entries = new();

            public (Tensor Cos, Tensor Sin) GetOrAdd(int[] pos, int tokens, long shape, long sections, long factors, RunState run,
                Func<(Tensor, Tensor)> make)
            {
                lock (_entries)
                {
                    for (var e = _entries.First; e != null; e = e.Next)
                    {
                        var v = e.Value;
                        if (v.Tokens != tokens || v.Shape != shape || v.Sections != sections || v.Factors != factors) continue;
                        if (!SamePositions(v.Pos, pos, tokens)) continue;
                        _entries.Remove(e);
                        _entries.AddFirst(e);
                        return (run.KeepLasting(v.A.CopyRef()), run.KeepLasting(v.B.CopyRef()));
                    }
                }
                (Tensor a, Tensor b) = make();
                var copy = new int[4 * tokens];
                Array.Copy(pos, copy, copy.Length);
                lock (_entries)
                {
                    _entries.AddFirst((copy, tokens, shape, sections, factors, a, b));
                    while (_entries.Count > Capacity)
                    {
                        var last = _entries.Last.Value;
                        _entries.RemoveLast();
                        last.A.Dispose();
                        last.B.Dispose();
                    }
                    return (run.KeepLasting(a.CopyRef()), run.KeepLasting(b.CopyRef()));
                }
            }

            private static bool SamePositions(int[] cached, int[] pos, int tokens)
                => pos.Length >= 4 * tokens && cached.AsSpan().SequenceEqual(pos.AsSpan(0, 4 * tokens));
        }

        /// <summary>The angles of ggml_rope_multi's VISION mode, [tokens * dims] (pair i of token t at t * dims + i, the pair
        /// (i, i + dims) of each head), for an override that turns the rows with its own kernel.</summary>
        protected static float[] VisionRotaryAngles(int[] pos, int tokens, int dims, int s0, int s1, int s2, int s3, float freqBase, float freqScale)
        {
            int sect = s0 + s1 + s2 + s3;
            float thetaScale = MathF.Pow(freqBase, -2.0f / dims);
            var angles = new float[(long)tokens * dims];
            System.Threading.Tasks.Parallel.For(0, tokens, t =>
            {
                float bt = pos[t], bh = pos[tokens + t], bw = pos[2 * tokens + t], be = pos[3 * tokens + t];
                float tt = bt, th = bh, tw = bw, te = be;
                for (int i = 0; i < dims; i++)
                {
                    int sector = i % sect;
                    if (sector == 0) tt = bt;
                    else if (sector == s0) th = bh;
                    else if (sector == s0 + s1) tw = bw;
                    else if (sector == s0 + s1 + s2) te = be;
                    float theta = sector < s0 ? tt : sector < s0 + s1 ? th : sector < s0 + s1 + s2 ? tw : te;
                    angles[(long)t * dims + i] = theta * freqScale;
                    tt *= thetaScale;
                    th *= thetaScale;
                    tw *= thetaScale;
                    te *= thetaScale;
                }
            });
            return angles;
        }

        /// <summary>
        /// ggml_rope_multi's VISION mode over x [d, heads, tokens] (d = 2 n_dims): pair (i, i + n_dims), i &lt; n_dims, turns
        /// by the angle of its section's axis (sections restart their frequencies: indep_sects), the positions axis-major
        /// [4 * tokens]. The angles are computed on the host as ggml-cpu computes them (each section's theta multiplied on
        /// by base^(-2 / n_dims) a pair), once for a set of positions (<see cref="VisionRotaryCache"/>: a tower's blocks all turn
        /// by the same, and so do its next images of that size); the rotation runs on the device as
        /// x * cos + (x_hi | x_lo) * (-sin | sin).
        /// </summary>
        protected virtual Tensor RopeVision(Tensor x, int[] pos, GraphNode n, RunState run, int positionsNode)
        {
            long[] ne = Ne(x);
            int d = (int)ne[0], heads = (int)ne[1], tokens = (int)ne[2];
            int dims = (int)n.Ip[0];
            if (ne[3] != 1) throw new NotSupportedException("batched vision rotary");
            if (2 * dims != d)
                throw new NotSupportedException($"vision rotary of {dims} dims over a {d}-wide head (it turns pairs (i, i + n_dims) of a 2 n_dims head)");
            int Ip(int i) => n.Ip.Length > i ? (int)n.Ip[i] : 0;
            int s0 = Ip(3), s1 = Ip(4), s2 = Ip(5), s3 = Ip(6), sect = s0 + s1 + s2 + s3;
            if (sect <= 0) throw new NotSupportedException("vision rotary without sections");
            float freqBase = n.Fp[0], freqScale = n.Fp[1], extFactor = n.Fp[2], attnFactor = n.Fp[3];
            if (extFactor != 0f) throw new NotSupportedException("YaRN vision rotary");
            if (pos.Length < 4L * tokens) throw new NotSupportedException($"vision rotary positions: {pos.Length} for {tokens} tokens (needs 4 a token)");
            long sections = ((long)s0 << 48) | ((long)s1 << 32) | ((long)s2 << 16) | (long)s3;
            long factors = ((long)BitConverter.SingleToInt32Bits(freqBase) << 32) ^ ((long)BitConverter.SingleToInt32Bits(freqScale) << 16)
                ^ BitConverter.SingleToInt32Bits(attnFactor);
            var tables = VisionRotaryCache.GetOrAdd(pos, tokens, d | (dims << 16), sections, factors, run, () =>
            {
                // Each pair's angle, as ggml-cpu computes it (each section's theta multiplied on by base^(-2 / n_dims) a pair).
                float[] angles = VisionRotaryAngles(pos, tokens, dims, s0, s1, s2, s3, freqBase, freqScale);
                var cos = new float[(long)tokens * d];
                var sin = new float[(long)tokens * d];
                System.Threading.Tasks.Parallel.For(0, tokens, t =>
                {
                    for (int i = 0; i < dims; i++)
                    {
                        float a = angles[(long)t * dims + i];
                        float cv = MathF.Cos(a) * attnFactor, sv = MathF.Sin(a) * attnFactor;
                        long at = (long)t * d + i;
                        cos[at] = cos[at + dims] = cv;
                        sin[at] = -sv;
                        sin[at + dims] = sv;
                    }
                });
                var cosT = new Tensor(Allocator, DType.Float32, tokens, 1, d);
                cosT.SetElementsAsFloat(cos);
                var sinT = new Tensor(Allocator, DType.Float32, tokens, 1, d);
                sinT.SetElementsAsFloat(sin);
                return (cosT, sinT);
            });
            Tensor x3 = run.Keep(Contig(x, run).View(tokens, heads, d));
            return ApplyVisionRotary(x3, tables.Cos, tables.Sin, dims, run);
        }

        /// <summary>
        /// <see cref="RopeVision"/>'s rotation: x3 [tokens, heads, d] (contiguous) turned by its tables [tokens, 1, d]
        /// (<paramref name="sin"/>'s first <paramref name="dims"/> values negated) as x * cos + (x_hi | x_lo) * sin. The default
        /// runs it as five ops; an executor with a kernel of the whole runs it in one pass.
        /// </summary>
        protected virtual Tensor ApplyVisionRotary(Tensor x3, Tensor cos, Tensor sin, int dims, RunState run)
        {
            var tables = (Cos: cos, Sin: sin);
            Tensor lo = run.Keep(x3.Narrow(2, 0, dims)), hi = run.Keep(x3.Narrow(2, dims, dims));
            Tensor swapped = run.Keep(Concat(In(hi, run), In(lo, run), 0, run));
            Tensor straight = run.Keep(Binary(x3, tables.Cos, run, (r, a, b) => Ops.Mul(r, a, b), GraphOp.Mul));
            Tensor turned = run.Keep(Binary(swapped, tables.Sin, run, (r, a, b) => Ops.Mul(r, a, b), GraphOp.Mul));
            return Ops.Add(null, straight, turned);
        }
    }
}
