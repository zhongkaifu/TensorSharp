// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp.Graph;

namespace TensorSharp.MLX
{
    /// <summary>
    /// DeepSeek V4/V4.1's IR ops on MLX's device (MlxNative.DeepSeekKernels.cs): <see cref="GraphOp.QuantRound"/> bit for bit,
    /// <see cref="GraphOp.PoolMax1d"/> exactly, and the hyper-connections <see cref="GraphOp.HcComb"/>, <see cref="GraphOp.HcPre"/>,
    /// <see cref="GraphOp.HcPost"/> in ggml-cpu's order: one kernel each, where the tensor executor's host references read the
    /// operands back (a synchronization a node). Operands not on MLX, or not F32, take the host reference.
    /// </summary>
    public sealed partial class MlxGraphExecutor
    {
        /// <summary>The DeepSeek ops this executor ran on the device (tests check that a supported shape took no host reference).</summary>
        internal long DeepSeekDeviceOps { get; private set; }

        private static bool OnDeviceF32(params Tensor[] tensors)
        {
            foreach (Tensor t in tensors)
                if (t != null && (t.Storage is not MlxStorage || t.ElementType != DType.Float32)) return false;
            return true;
        }

        private static int[] Shape(params long[] sizes)
        {
            var shape = new int[sizes.Length];
            for (int i = 0; i < sizes.Length; i++) shape[i] = checked((int)sizes[i]);
            return shape;
        }

        protected override Tensor QuantRound(Tensor x, int mode, RunState run)
        {
            long values = x.ElementCount();
            int block = QuantRounding.Block(mode);
            if (!OnDeviceF32(x) || !x.IsContiguous() || values == 0 || values > int.MaxValue || Ne(x)[0] % block != 0)
                return base.QuantRound(x, mode, run);
            MlxNative.MlxArray view = default, flat = default, y = default;
            try
            {
                view = View(x);
                flat = MlxNative.Reshape(view, new[] { (int)values });
                y = MlxNative.QuantRound(flat, new[] { (int)values }, values, mode);
                DeepSeekDeviceOps++;
                return Wrap(y, x.Sizes);
            }
            finally
            {
                MlxNative.FreeArray(view); MlxNative.FreeArray(flat); MlxNative.FreeArray(y);
            }
        }

        /// <summary>BF16 rounding (<see cref="GraphOp.Cast"/> to BF16) on the device (a Metal kernel with
        /// <see cref="QuantRounding.Bf16"/>'s bits).</summary>
        protected override Tensor RoundToBf16(Tensor x, RunState run)
        {
            long values = x.ElementCount();
            if (!OnDeviceF32(x) || !x.IsContiguous() || values == 0 || values > int.MaxValue)
                return base.RoundToBf16(x, run);
            MlxNative.MlxArray view = default, flat = default, y = default;
            try
            {
                view = View(x);
                flat = MlxNative.Reshape(view, new[] { (int)values });
                y = MlxNative.RoundBf16(flat, (int)values);
                return Wrap(y, x.Sizes);
            }
            finally
            {
                MlxNative.FreeArray(view); MlxNative.FreeArray(flat); MlxNative.FreeArray(y);
            }
        }

        protected override Tensor PoolMax1d(Tensor x, Value pins, int block, RunState run)
        {
            long[] ne = Ne(x);
            long width = ne[0], rows = x.ElementCount() / Math.Max(1, width), blocks = block > 0 ? (width + block - 1) / block : 0;
            bool hasPins = pins.Tensor != null || pins.Ints != null;
            Tensor p = pins.Tensor;
            if (hasPins && (p == null || p.Storage is not MlxStorage || p.ElementType != DType.Int32 || !p.IsContiguous()))
            {
                // Host pins (a step's positions): uploaded, not a reason to read the scores back.
                int[] ints = pins.Ints ?? p.GetElementsAsInt((int)p.ElementCount());
                p = run.Keep(new Tensor(Allocator, DType.Int32, ints.Length));
                p.SetElementsAsInt(ints);
            }
            if (block < 1 || !OnDeviceF32(x) || !x.IsContiguous() || rows * width > int.MaxValue || rows * blocks > int.MaxValue
                || (hasPins && p.ElementCount() < rows))
                return base.PoolMax1d(x, pins, block, run);
            MlxNative.MlxArray view = default, rows2 = default, pv = default, pflat = default, y = default;
            try
            {
                view = View(x);
                rows2 = MlxNative.Reshape(view, new[] { (int)rows, (int)width });
                if (hasPins)
                {
                    pv = View(p);
                    pflat = MlxNative.Reshape(pv, new[] { (int)p.ElementCount() });
                }
                y = MlxNative.PoolMax1d(rows2, hasPins ? pflat : null, new[] { (int)rows, (int)blocks }, (int)rows, (int)width, block);
                ne[0] = blocks;
                DeepSeekDeviceOps++;
                return Wrap(y, Sizes(ne));
            }
            finally
            {
                MlxNative.FreeArray(view); MlxNative.FreeArray(rows2); MlxNative.FreeArray(pv); MlxNative.FreeArray(pflat); MlxNative.FreeArray(y);
            }
        }

        protected override Tensor HcComb(Tensor mixes, Tensor scale, Tensor baseW, int iters, float eps, RunState run)
        {
            long width = Ne(mixes)[0], tokens = mixes.ElementCount() / Math.Max(1, width);
            int hc = HcStreams(width);
            if (hc == 0 || hc > 8 || iters < 1 || scale.ElementCount() < 3 || baseW.ElementCount() != width
                || !OnDeviceF32(mixes, scale, baseW) || !mixes.IsContiguous() || !scale.IsContiguous() || !baseW.IsContiguous()
                || tokens > int.MaxValue)
                return base.HcComb(mixes, scale, baseW, iters, eps, run);
            MlxNative.MlxArray m = default, m2 = default, s = default, b = default, y = default;
            try
            {
                m = View(mixes);
                m2 = MlxNative.Reshape(m, new[] { (int)tokens, (int)width });
                s = View(scale);
                b = View(baseW);
                y = MlxNative.HcComb(m2, s, b, (int)tokens, hc, iters, eps);
                DeepSeekDeviceOps++;
                return Wrap(y, new long[] { tokens, hc, hc });
            }
            finally
            {
                MlxNative.FreeArray(m); MlxNative.FreeArray(m2); MlxNative.FreeArray(s); MlxNative.FreeArray(b); MlxNative.FreeArray(y);
            }
        }

        protected override Tensor HcPre(Tensor x, Tensor weights, RunState run)
        {
            long[] nx = Ne(x);
            long e = nx[0], hc = nx[1], n = nx[2];
            if (nx[3] != 1 || weights.ElementCount() != hc * n || Ne(weights)[0] != hc || !OnDeviceF32(x, weights)
                || !x.IsContiguous() || !weights.IsContiguous() || e * hc * n > int.MaxValue)
                return base.HcPre(x, weights, run);
            MlxNative.MlxArray xv = default, x3 = default, wv = default, w2 = default, y = default;
            try
            {
                xv = View(x);
                x3 = MlxNative.Reshape(xv, Shape(n, hc, e));
                wv = View(weights);
                w2 = MlxNative.Reshape(wv, Shape(n, hc));
                y = MlxNative.HcPre(x3, w2, (int)n, (int)hc, (int)e);
                DeepSeekDeviceOps++;
                return Wrap(y, Sizes(stackalloc long[] { e, n }));
            }
            finally
            {
                MlxNative.FreeArray(xv); MlxNative.FreeArray(x3); MlxNative.FreeArray(wv); MlxNative.FreeArray(w2); MlxNative.FreeArray(y);
            }
        }

        protected override Tensor HcPost(Tensor x, Tensor residual, Tensor post, Tensor comb, RunState run)
        {
            long[] nr = Ne(residual);
            long e = nr[0], hc = nr[1], n = nr[2];
            if (nr[3] != 1 || x.ElementCount() != e * n || Ne(x)[0] != e || post.ElementCount() != hc * n || Ne(post)[0] != hc
                || (comb != null && comb.ElementCount() != hc * hc * n) || !OnDeviceF32(x, residual, post, comb)
                || !x.IsContiguous() || !residual.IsContiguous() || !post.IsContiguous() || (comb != null && !comb.IsContiguous())
                || e * hc * n > int.MaxValue)
                return base.HcPost(x, residual, post, comb, run);
            MlxNative.MlxArray xv = default, x2 = default, rv = default, r3 = default, pv = default, p2 = default, cv = default, c3 = default, y = default;
            try
            {
                xv = View(x); x2 = MlxNative.Reshape(xv, Shape(n, e));
                rv = View(residual); r3 = MlxNative.Reshape(rv, Shape(n, hc, e));
                pv = View(post); p2 = MlxNative.Reshape(pv, Shape(n, hc));
                if (comb != null) { cv = View(comb); c3 = MlxNative.Reshape(cv, Shape(n, hc, hc)); }
                y = MlxNative.HcPost(x2, r3, p2, comb != null ? c3 : null, (int)n, (int)hc, (int)e);
                DeepSeekDeviceOps++;
                return Wrap(y, Sizes(stackalloc long[] { e, hc, n }));
            }
            finally
            {
                MlxNative.FreeArray(xv); MlxNative.FreeArray(x2); MlxNative.FreeArray(rv); MlxNative.FreeArray(r3); MlxNative.FreeArray(pv);
                MlxNative.FreeArray(p2); MlxNative.FreeArray(cv); MlxNative.FreeArray(c3); MlxNative.FreeArray(y);
            }
        }
    }
}
