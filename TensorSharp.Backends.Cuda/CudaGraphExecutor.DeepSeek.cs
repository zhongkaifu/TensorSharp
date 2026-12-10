// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

using TensorSharp.Graph;

namespace TensorSharp.Cuda
{
    /// <summary>
    /// DeepSeek V4/V4.1's IR ops on the CUDA graph executor, on the direct engine's kernels (tensorsharp_dsv4_kernels.cu):
    /// <see cref="GraphOp.HcComb"/> on ts_dsv4_hc_gates_comb_f32 (its mixes scaled by one), <see cref="GraphOp.HcPre"/> on
    /// ts_dsv4_hc_collapse_f32, <see cref="GraphOp.HcPost"/> on ts_dsv4_hc_post_f32 (an identity comb where the op has none),
    /// <see cref="GraphOp.QuantRound"/> and <see cref="GraphOp.PoolMax1d"/> on ts_graph_quant_round_f32 / ts_graph_pool_max1d_f32,
    /// and a descending <see cref="GraphOp.Argsort"/> of up to 2,048 columns as the wide top-k of every column (the same stable
    /// order). The direct kernels take hc = 4; other shapes, and operands not on this device, take the host references.
    /// </summary>
    public sealed partial class CudaGraphExecutor
    {
        /// <summary>The direct engine's module, or null where it cannot load (or a graph is being captured and it is not loaded).</summary>
        private Dsv4Kernels DeepSeekKernels
        {
            get
            {
                if (_moeKernels == null && (_moeKernelsMissing || CudaGraphCapture.IsCapturing((CudaAllocator)Allocator))) return null;
                return MoeKernels;
            }
        }

        /// <summary>The DeepSeek ops this executor ran on the device (tests check that a supported shape took no host reference).</summary>
        internal long DeepSeekDeviceOps { get; private set; }

        /// <summary>Make the operands device-current, run <paramref name="launch"/> on the allocator's stream, mark the results written.</summary>
        private void LaunchDsv4(Tensor[] inputs, Tensor[] outputs, Action<Dsv4Kernels, IntPtr> launch, Dsv4Kernels dk)
        {
            var cuda = (CudaAllocator)Allocator;
            for (int i = 0; i < inputs.Length; i++) RequireDevice(inputs[i], cuda.DeviceId, "input", i);
            for (int i = 0; i < outputs.Length; i++) RequireDevice(outputs[i], cuda.DeviceId, "output", i);
            foreach (Tensor t in inputs) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
            foreach (Tensor t in outputs) ((CudaStorage)t.Storage).EnsureDeviceCurrent();
            cuda.Context.MakeCurrent();
            launch(dk, cuda.Stream.Handle);
            foreach (Tensor t in outputs) ((CudaStorage)t.Storage).MarkDeviceModified();
            DeepSeekDeviceOps++;
        }

        private static bool Contiguous(params Tensor[] tensors)
        {
            foreach (Tensor t in tensors)
                if (t != null && !t.IsContiguous()) return false;
            return true;
        }

        protected override Tensor HcComb(Tensor mixes, Tensor scale, Tensor baseW, int iters, float eps, RunState run)
        {
            long width = Ne(mixes)[0], n = mixes.ElementCount() / Math.Max(1, width);
            Dsv4Kernels dk;
            if (width != 24 || iters < 1 || scale.ElementCount() < 3 || baseW.ElementCount() != 24 || n < 1 || n > int.MaxValue
                || !AllF32OnDevice(mixes, scale, baseW) || !Contiguous(mixes, scale, baseW) || (dk = DeepSeekKernels) == null)
                return base.HcComb(mixes, scale, baseW, iters, eps, run);
            var comb = new Tensor(Allocator, DType.Float32, n, 4, 4);
            using Tensor ones = Ones(n);
            using var pre = new Tensor(Allocator, DType.Float32, n, 4);
            using var post = new Tensor(Allocator, DType.Float32, n, 4);
            // The engine's gates and comb for every token at once; the gates are scratch (the family takes them from the mixes).
            LaunchDsv4(new[] { mixes, scale, baseW, ones }, new[] { comb, pre, post },
                (k, stream) => k.HcGatesComb(mixes, ones, Ptr(scale), Ptr(baseW), pre, post, comb, (int)n, iters, eps, stream), dk);
            return comb;
        }

        private Tensor _ones;
        private readonly List<Tensor> _retiredOnes = new();

        /// <summary><paramref name="n"/> ones (the comb kernel's unit norms): a view of ones kept from an earlier step, made (and
        /// filled once) outside a recording; a fill a call where a recording needs more than are kept. A grown copy keeps the
        /// smaller one alive with the executor (a recorded step reads it). HcComb had filled a fresh one at every site, 80
        /// launches a V4.1 decode step.</summary>
        private Tensor Ones(long n)
        {
            if (_ones == null || _ones.ElementCount() < n)
            {
                if (CudaGraphCapture.IsCapturing((CudaAllocator)Allocator))
                {
                    var fresh = new Tensor(Allocator, DType.Float32, n);
                    Ops.Fill(fresh, 1f);
                    return fresh;
                }
                if (_ones != null) _retiredOnes.Add(_ones);
                _ones = new Tensor(Allocator, DType.Float32, Math.Max(n, 4096));
                Ops.Fill(_ones, 1f);
            }
            return _ones.Narrow(0, 0, n);
        }

        protected override Tensor HcPre(Tensor x, Tensor weights, RunState run)
        {
            long[] nx = Ne(x);
            long e = nx[0], hc = nx[1], n = nx[2];
            Dsv4Kernels dk;
            if (hc != 4 || nx[3] != 1 || weights.ElementCount() != 4 * n || Ne(weights)[0] != 4 || e > int.MaxValue || n > int.MaxValue
                || !AllF32OnDevice(x, weights) || !Contiguous(x, weights) || (dk = DeepSeekKernels) == null)
                return base.HcPre(x, weights, run);
            var y = new Tensor(Allocator, DType.Float32, Sizes(stackalloc long[] { e, n }));
            LaunchDsv4(new[] { x, weights }, new[] { y }, (k, stream) => k.HcCollapse(x, weights, y, (int)n, (int)e, stream), dk);
            return y;
        }

        protected override Tensor HcPost(Tensor x, Tensor residual, Tensor post, Tensor comb, RunState run)
        {
            long[] nr = Ne(residual);
            long e = nr[0], hc = nr[1], n = nr[2];
            Dsv4Kernels dk;
            if (hc != 4 || nr[3] != 1 || x.ElementCount() != e * n || Ne(x)[0] != e || post.ElementCount() != 4 * n || Ne(post)[0] != 4
                || (comb != null && comb.ElementCount() != 16 * n) || 4 * e > int.MaxValue || n > int.MaxValue
                || !AllF32OnDevice(x, residual, post, comb) || !Contiguous(x, residual, post, comb) || (dk = DeepSeekKernels) == null)
                return base.HcPost(x, residual, post, comb, run);
            Tensor mix = comb;
            if (mix == null)
            {
                // The identity mixing: each stream keeps its own residual (adding the other streams' zero products is exact).
                var identity = new float[16 * n];
                for (long t = 0; t < n; t++)
                    for (int s = 0; s < 4; s++) identity[t * 16 + s * 5] = 1f;
                mix = run.Keep(new Tensor(Allocator, DType.Float32, n, 4, 4));
                mix.SetElementsAsFloat(identity);
            }
            var y = new Tensor(Allocator, DType.Float32, Sizes(stackalloc long[] { e, 4, n }));
            LaunchDsv4(new[] { x, residual, post, mix }, new[] { y }, (k, stream) => k.HcPost(residual, x, post, mix, y, (int)n, (int)e, stream), dk);
            return y;
        }

        protected override Tensor QuantRound(Tensor x, int mode, RunState run)
        {
            int block = QuantRounding.Block(mode);
            long values = x.ElementCount();
            Dsv4Kernels dk;
            if (values == 0 || Ne(x)[0] % block != 0 || !AllF32OnDevice(x) || !x.IsContiguous() || (dk = DeepSeekKernels) == null
                || !dk.HasGraphDeepSeekOps)
                return base.QuantRound(x, mode, run);
            var y = new Tensor(Allocator, DType.Float32, x.Sizes);
            LaunchDsv4(new[] { x }, new[] { y }, (k, stream) => k.QuantRound(x, y, values / block, mode, stream), dk);
            return y;
        }

        private static int s_bf16HostNoted;

        /// <summary>BF16 rounding (<see cref="GraphOp.Cast"/> to BF16) on the device: a copy rounded in place by
        /// ts_ltx25_round_bf16 (tensorsharp_ltx25.ptx, the same bits as <see cref="QuantRounding.Bf16"/>). Without that module the
        /// host rounds (said once).</summary>
        protected override Tensor RoundToBf16(Tensor x, RunState run)
        {
            if (AllF32OnDevice(x) && x.ElementCount() is > 0 and <= int.MaxValue)
            {
                var y = new Tensor(Allocator, DType.Float32, x.Sizes);
                CopyInto(y, x);
                if (CudaLtx25PromptOps.TryRoundBf16(y)) return y;
                y.Dispose();
            }
            if (System.Threading.Interlocked.Exchange(ref s_bf16HostNoted, 1) == 0)
                Console.Error.WriteLine("[cuda graph] BF16 rounding runs on the host: tensorsharp_ltx25.ptx (ts_ltx25_round_bf16) is not loaded");
            return base.RoundToBf16(x, run);
        }

        protected override Tensor PoolMax1d(Tensor x, Value pins, int block, RunState run)
        {
            long[] ne = Ne(x);
            long width = ne[0], rows = x.ElementCount() / Math.Max(1, width);
            bool hasPins = pins.Tensor != null || pins.Ints != null;
            Dsv4Kernels dk;
            if (block < 1 || width > int.MaxValue || !AllF32OnDevice(x) || !x.IsContiguous() || (dk = DeepSeekKernels) == null
                || !dk.HasGraphDeepSeekOps)
                return base.PoolMax1d(x, pins, block, run);
            Tensor p = pins.Tensor;
            if (hasPins && !DeviceInts(p))
            {
                // Host pins (a step's positions): uploaded rather than reading the scores back.
                int[] ints = pins.Ints ?? p.GetElementsAsInt((int)p.ElementCount());
                p = run.Keep(new Tensor(Allocator, DType.Int32, ints.Length));
                p.SetElementsAsInt(ints);
            }
            if (hasPins && p.ElementCount() < rows) return base.PoolMax1d(x, pins, block, run);
            ne[0] = (width + block - 1) / block;
            var y = new Tensor(Allocator, DType.Float32, Sizes(ne));
            Tensor[] inputs = hasPins ? new[] { x, p } : new[] { x };
            LaunchDsv4(inputs, new[] { y }, (k, stream) => k.PoolMax1d(x, hasPins ? Ptr(p) : IntPtr.Zero, y, rows, (int)width, block, stream), dk);
            return y;
        }

        /// <summary>A descending argsort of up to <see cref="CudaGraphKernels.TopKWideMaxPicks"/> columns is the wide top-k of every
        /// column (largest first, a tie to the lower column: the host sort's order); ascending sorts and wider rows sort on the
        /// host.</summary>
        protected override Value Argsort(Tensor x, int order, RunState run)
        {
            CudaGraphKernels kernels = Kernels;
            long cols = x.Sizes[^1], rows = x.ElementCount() / Math.Max(1, cols);
            if (order == 0 || kernels == null || cols < 1 || cols > CudaGraphKernels.TopKWideMaxPicks || rows > int.MaxValue
                || !AllF32OnDevice(x) || !x.IsContiguous())
                return base.Argsort(x, order, run);
            var ids = new Tensor(Allocator, DType.Int32, x.Sizes);
            Launch(new[] { x }, ids, (kn, stream) => kn.LaunchTopKWide(Ptr(x), Ptr(ids), (int)rows, (int)cols, (int)cols, stream));
            DeepSeekDeviceOps++;
            return new Value { Tensor = run.Keep(ids) };
        }
    }
}
