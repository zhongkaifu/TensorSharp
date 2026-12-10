// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Threading.Tasks;

namespace TensorSharp.Graph
{
    /// <summary>
    /// DeepSeek V4/V4.1's ops on the tensor executors' host (the reference every executor is held to, and the managed
    /// backend's kernels): <see cref="GraphOp.HcComb"/>, <see cref="GraphOp.HcPre"/>, <see cref="GraphOp.HcPost"/>,
    /// <see cref="GraphOp.QuantRound"/>, <see cref="GraphOp.PoolMax1d"/> and <see cref="GraphOp.Argsort"/>. Executors with a
    /// device kernel override them; the arithmetic is ggml-cpu's (TensorSharp.GGML.Native/dsv41_quant.h for the rounding), in
    /// its order.
    /// </summary>
    public abstract partial class TensorGraphExecutor
    {
        /// <summary>The streams a hyper-connection's mixes width <paramref name="width"/> = (2 + hc) hc describes, or 0.</summary>
        public static int HcStreams(long width)
        {
            for (int i = 1; (long)i * i + 2L * i <= width; i++)
                if ((2L + i) * i == width) return i;
            return 0;
        }

        /// <summary>ggml_dsv4_hc_comb on the host (any hc; ggml's kernels take 4): mixes [(2 + hc) hc, n], scale [3+],
        /// base [(2 + hc) hc] -> [hc (dst), hc (src), n].</summary>
        protected virtual Tensor HcComb(Tensor mixes, Tensor scale, Tensor baseW, int iters, float eps, RunState run)
        {
            long[] nm = Ne(mixes);
            long width = nm[0], n = mixes.ElementCount() / Math.Max(1, width);
            int hc = HcStreams(width);
            if (hc == 0) throw new NotSupportedException($"HcComb: a mixes width of {width} is no (2 + hc) hc");
            if (iters < 1) throw new NotSupportedException("HcComb: one Sinkhorn iteration at least");
            if (scale.ElementCount() < 3 || baseW.ElementCount() != width)
                throw new NotSupportedException($"HcComb: scale has {scale.ElementCount()} values (3 at least), base {baseW.ElementCount()} ({width})");
            float[] mv = HostFloats(mixes, run), sv = HostFloats(scale, run), bv = HostFloats(baseW, run);
            int hh = hc * hc, offset = 2 * hc;
            float scaleComb = sv[2];
            var result = new float[n * hh];
            Parallel.For(0, n, t =>
            {
                Span<float> comb = hh <= 64 ? stackalloc float[hh] : new float[hh];
                long src0 = t * width;
                for (int isrc = 0; isrc < hc; isrc++)
                {
                    float max = float.NegativeInfinity;
                    for (int idst = 0; idst < hc; idst++)
                    {
                        int idx = idst + hc * isrc;
                        float v = mv[src0 + offset + idx] * scaleComb + bv[offset + idx];
                        comb[idx] = v;
                        if (v > max) max = v;
                    }
                    float sum = 0f;
                    for (int idst = 0; idst < hc; idst++)
                    {
                        int idx = idst + hc * isrc;
                        float v = MathF.Exp(comb[idx] - max);
                        comb[idx] = v;
                        sum += v;
                    }
                    float inv = 1f / sum;
                    for (int idst = 0; idst < hc; idst++) comb[idst + hc * isrc] = comb[idst + hc * isrc] * inv + eps;
                }
                HcNormalizeDst(comb, hc, eps);
                for (int i = 1; i < iters; i++)
                {
                    // Each src column over its dst entries, then each dst row again.
                    for (int isrc = 0; isrc < hc; isrc++)
                    {
                        float sum = eps;
                        for (int idst = 0; idst < hc; idst++) sum += comb[idst + hc * isrc];
                        float inv = 1f / sum;
                        for (int idst = 0; idst < hc; idst++) comb[idst + hc * isrc] *= inv;
                    }
                    HcNormalizeDst(comb, hc, eps);
                }
                comb.CopyTo(result.AsSpan((int)(t * hh), hh));
            });
            var tensor = new Tensor(Allocator, DType.Float32, n, hc, hc);
            tensor.SetElementsAsFloat(result);
            return tensor;
        }

        /// <summary>Every dst row of a comb matrix divided by eps + its sum over src (ggml's ggml_dsv4_hc_comb_norm_cols).</summary>
        private static void HcNormalizeDst(Span<float> comb, int hc, float eps)
        {
            for (int idst = 0; idst < hc; idst++)
            {
                float sum = eps;
                for (int isrc = 0; isrc < hc; isrc++) sum += comb[idst + hc * isrc];
                float inv = 1f / sum;
                for (int isrc = 0; isrc < hc; isrc++) comb[idst + hc * isrc] *= inv;
            }
        }

        /// <summary>ggml_dsv4_hc_pre on the host: x [n_embd, hc, n], weights [hc, n] -> [n_embd, n].</summary>
        protected virtual Tensor HcPre(Tensor x, Tensor weights, RunState run)
        {
            long[] nx = Ne(x), nw = Ne(weights);
            long e = nx[0], hc = nx[1], n = nx[2];
            if (nx[3] != 1 || nw[0] != hc || nw[1] != n || weights.ElementCount() != hc * n)
                throw new NotSupportedException($"HcPre: x [{string.Join(",", nx)}] with weights [{string.Join(",", nw)}]");
            float[] xv = HostFloats(x, run), wv = HostFloats(weights, run);
            var result = new float[e * n];
            Parallel.For(0, n, t =>
            {
                long xo = t * hc * e, wo = t * hc, ro = t * e;
                for (long i = 0; i < e; i++)
                {
                    float sum = 0f;
                    for (long h = 0; h < hc; h++) sum += xv[xo + h * e + i] * wv[wo + h];
                    result[ro + i] = sum;
                }
            });
            var tensor = new Tensor(Allocator, DType.Float32, Sizes(stackalloc long[] { e, n }));
            tensor.SetElementsAsFloat(result);
            return tensor;
        }

        /// <summary>ggml_dsv4_hc_post on the host: x [n_embd, n], residual [n_embd, hc, n], post [hc, n], comb [hc, hc, n] or
        /// none (the identity) -> [n_embd, hc, n].</summary>
        protected virtual Tensor HcPost(Tensor x, Tensor residual, Tensor post, Tensor comb, RunState run)
        {
            long[] nx = Ne(x), nr = Ne(residual), np = Ne(post);
            long e = nx[0], n = nx[1], hc = nr[1];
            if (nx[2] != 1 || nx[3] != 1 || nr[0] != e || nr[2] != n || nr[3] != 1 || np[0] != hc || np[1] != n
                || (comb != null && comb.ElementCount() != hc * hc * n))
                throw new NotSupportedException($"HcPost: x [{string.Join(",", nx)}], residual [{string.Join(",", nr)}], post [{string.Join(",", np)}]");
            float[] xv = HostFloats(x, run), rv = HostFloats(residual, run), pv = HostFloats(post, run);
            float[] cv = comb != null ? HostFloats(comb, run) : null;
            var result = new float[e * hc * n];
            Parallel.For(0, n, t =>
            {
                long xo = t * e, ro = t * hc * e, po = t * hc, co = t * hc * hc;
                for (long dst = 0; dst < hc; dst++)
                {
                    float p = pv[po + dst];
                    for (long i = 0; i < e; i++)
                    {
                        float sum = xv[xo + i] * p;
                        if (cv != null)
                            for (long src = 0; src < hc; src++) sum += rv[ro + src * e + i] * cv[co + dst + hc * src];
                        else
                            sum += rv[ro + dst * e + i];
                        result[ro + dst * e + i] = sum;
                    }
                }
            });
            var tensor = new Tensor(Allocator, DType.Float32, Sizes(stackalloc long[] { e, hc, n }));
            tensor.SetElementsAsFloat(result);
            return tensor;
        }

        /// <summary>A new F32 tensor of <paramref name="x"/>'s values (F32) each rounded to BF16 (to nearest, ties to even; NaN and
        /// infinities keep their bits: <see cref="QuantRounding.Bf16"/>): <see cref="GraphOp.Cast"/> to
        /// <see cref="GraphFormat.BF16"/>. On the host here; executors with a device kernel override it.</summary>
        protected virtual Tensor RoundToBf16(Tensor x, RunState run)
        {
            float[] v = HostFloats(x, run);
            Parallel.For(0, (v.LongLength + 65535) / 65536, chunk =>
            {
                long first = chunk * 65536, end = Math.Min(v.LongLength, first + 65536);
                for (long i = first; i < end; i++) v[i] = QuantRounding.Bf16(v[i]);
            });
            var tensor = new Tensor(Allocator, DType.Float32, x.Sizes);
            tensor.SetElementsAsFloat(v);
            return tensor;
        }

        /// <summary><see cref="GraphOp.QuantRound"/> on the host (<see cref="QuantRounding"/>): x F32, its rows whole blocks.</summary>
        protected virtual Tensor QuantRound(Tensor x, int mode, RunState run)
        {
            int block = QuantRounding.Block(mode);
            long[] nx = Ne(x);
            if (nx[0] % block != 0)
                throw new NotSupportedException($"QuantRound mode {mode}: a row of {nx[0]} is no whole number of {block}-value blocks");
            float[] v = HostFloats(x, run);
            long groups = v.LongLength / block;
            Parallel.For(0, (groups + 255) / 256, chunk =>
            {
                long first = chunk * 256 * block, end = Math.Min(v.LongLength, first + 256L * block);
                QuantRounding.Round(v.AsSpan((int)first, (int)(end - first)), mode);
            });
            var tensor = new Tensor(Allocator, DType.Float32, Sizes(nx));
            tensor.SetElementsAsFloat(v);
            return tensor;
        }

        /// <summary><see cref="GraphOp.PoolMax1d"/> on the host: each row's block maxima (fmaxf: a NaN is passed over, a block of
        /// -inf is -inf), the block holding a row's pin +inf.</summary>
        protected virtual Tensor PoolMax1d(Tensor x, Value pins, int block, RunState run)
        {
            if (block < 1) throw new NotSupportedException("PoolMax1d: a block of one column at least");
            long[] nx = Ne(x);
            long cols = nx[0], rows = x.ElementCount() / Math.Max(1, cols), blocks = (cols + block - 1) / block;
            int[] pin = pins.Tensor != null || pins.Ints != null ? Ints(pins) : null;
            if (pin != null && pin.Length < rows)
                throw new NotSupportedException($"PoolMax1d: {pin.Length} pins for {rows} rows");
            float[] v = HostFloats(x, run);
            var result = new float[rows * blocks];
            Parallel.For(0, rows, r =>
            {
                long pinned = pin != null && pin[r] >= 0 ? pin[r] / block : -1;
                for (long b = 0; b < blocks; b++)
                {
                    float best = float.NegativeInfinity;
                    long end = Math.Min(cols, (b + 1) * block);
                    for (long c = b * block; c < end; c++)
                    {
                        float value = v[r * cols + c];
                        if (value > best) best = value;
                    }
                    result[r * blocks + b] = b == pinned ? float.PositiveInfinity : best;
                }
            });
            nx[0] = blocks;
            var tensor = new Tensor(Allocator, DType.Float32, Sizes(nx));
            tensor.SetElementsAsFloat(result);
            return tensor;
        }

        /// <summary>
        /// ggml_argsort on the host: each row's column order, ascending (<paramref name="order"/> 0) or descending (1) by
        /// value as <see cref="float.CompareTo(float)"/> orders values (a NaN below every number), a tie to the lower column
        /// either way: a stable sort, so every executor that sorts on the device answers the same ids (ggml's own argsorts
        /// leave ties in their kernels' order).
        /// </summary>
        protected virtual Value Argsort(Tensor x, int order, RunState run)
        {
            long cols = x.Sizes[^1], rows = x.ElementCount() / Math.Max(1, cols);
            float[] v = x.ElementType == DType.Float32 ? x.GetElementsAsFloat((int)x.ElementCount()) : HostFloats(x, run);
            var ids = new int[rows * cols];
            bool descending = order != 0;
            Parallel.For(0, rows, r =>
            {
                var keys = new float[cols];
                var row = new int[cols];
                Array.Copy(v, r * cols, keys, 0, cols);
                for (int c = 0; c < cols; c++) row[c] = c;
                // A stable order: the value's, then the column's.
                Array.Sort(row, (a, b) =>
                {
                    int cmp = keys[a].CompareTo(keys[b]);
                    if (descending) cmp = -cmp;
                    return cmp != 0 ? cmp : a.CompareTo(b);
                });
                Array.Copy(row, 0, ids, r * cols, cols);
            });
            return new Value { Tensor = IntTensor(ids, x.Sizes.ToArray(), run), Ints = ids };
        }
    }
}
