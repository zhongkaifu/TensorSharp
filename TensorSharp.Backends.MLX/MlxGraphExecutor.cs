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

namespace TensorSharp.MLX
{
    /// <summary>
    /// MLX's executor plugin: programs run node by node on MLX arrays (lazily, as MLX evaluates), with
    /// MLX's quantized products and fused attention.
    /// </summary>
    public sealed partial class MlxGraphExecutor : TensorGraphExecutor
    {
        [System.Diagnostics.CodeAnalysis.SuppressMessage("Usage", "CA2255", Justification = "Registers the backend when its assembly loads.")]
        [ModuleInitializer]
        internal static void Register()
        {
            GraphExecutors.Register(typeof(MlxAllocator), allocator => new MlxGraphExecutor(allocator));
            // The resident quantized weights live under their cache keys: their owners drop them through DeviceResidency (D02).
            DeviceResidency.RegisterWeightReleaser(typeof(MlxAllocator),
                (allocator, cacheKey) => MlxQuantizedOps.ReleaseQuantizedWeight((MlxAllocator)allocator, cacheKey));
            // The device's resident weights (MLX caches them by device id), and MLX's buffer cache, which is the process's
            // (MlxBackend.ClearCache), not one allocator's pool.
            DeviceResidency.RegisterWeightCacheClearer(typeof(MlxAllocator),
                allocator => MlxQuantizedOps.ClearDeviceCache(((MlxAllocator)allocator).DeviceId));
            DeviceResidency.RegisterSharedCacheClearer(typeof(MlxAllocator), _ => MlxBackend.ClearCache());
            // A raw quantized weight can wrap caller-owned mmap bytes. Array frees use a worker queue and kernels can
            // execute asynchronously, so model retirement waits for both before those host bytes are released.
            DeviceResidency.RegisterSynchronizer(typeof(MlxAllocator), _ => MlxBackend.Synchronize());
        }

        public MlxGraphExecutor(IAllocator allocator) : base(allocator)
        {
            bool deviceGreedy = Environment.GetEnvironmentVariable("TS_MLX_DEVICE_GREEDY") != "0";
            bool sparseQsa = Environment.GetEnvironmentVariable("TS_MLX_SPARSE_QSA") == "1" && DeviceTopKAndMask
                && Environment.GetEnvironmentVariable("TS_MLX_LIGHTNING_INDEXER") != "0";
            Capabilities = base.Capabilities with
            {
                GreedyIdOutputs = deviceGreedy,
                GreedyPromptIds = deviceGreedy,
                StructuralCausalMasks = Environment.GetEnvironmentVariable("TS_MLX_STRUCTURAL_CAUSAL_MASKS") != "0",
                SparsePrefillSelectedCells = sparseQsa,
                SparseDecodeSelectedCells = sparseQsa && Environment.GetEnvironmentVariable("TS_MLX_SPARSE_QSA_DECODE") == "1",
            };
        }

        public override GraphCapabilities Capabilities { get; }

        /// <summary>The residual add and the next RMSNorm as MLX's fused kernel (the per-op layer's
        /// TryAddRmsNorm).</summary>
        protected override bool TryAddWeightedNorm(Tensor a, Tensor b, Tensor weight, float eps, out Tensor sum, out Tensor normed)
        {
            sum = normed = null;
            long cols = a.Sizes[^1], rows = a.ElementCount() / cols;
            if (!(a.Storage is MlxStorage && b.Storage is MlxStorage && weight.Storage is MlxStorage)
                || a.ElementType != DType.Float32 || b.ElementType != DType.Float32 || weight.ElementType != DType.Float32
                || weight.ElementCount() != cols || !a.IsContiguous() || !b.IsContiguous() || !weight.IsContiguous())
                return false;
            MlxNative.MlxArray av = default, bv = default, wv = default, s = default, n = default;
            try
            {
                av = ((MlxStorage)a.Storage).CreateArrayView(new[] { (int)rows, (int)cols }, new[] { cols, 1L }, a.StorageOffset);
                bv = ((MlxStorage)b.Storage).CreateArrayView(new[] { (int)rows, (int)cols }, new[] { cols, 1L }, b.StorageOffset);
                wv = ((MlxStorage)weight.Storage).CreateArrayView(new[] { (int)cols }, new[] { 1L }, weight.StorageOffset);
                (s, n) = MlxNative.AddRmsNorm(av, bv, wv, eps, (int)rows, (int)cols);
                sum = new Tensor(Allocator, DType.Float32, a.Sizes);
                ((MlxStorage)sum.Storage).ReplaceDeviceArray(MlxNative.Reshape(s, ToInts(a.Sizes)));
                normed = new Tensor(Allocator, DType.Float32, a.Sizes);
                ((MlxStorage)normed.Storage).ReplaceDeviceArray(MlxNative.Reshape(n, ToInts(a.Sizes)));
                return true;
            }
            finally
            {
                foreach (var x in new[] { av, bv, wv, s, n }) MlxNative.FreeArray(x);
            }
        }

        private static int[] ToInts(ReadOnlySpan<long> sizes)
        {
            var r = new int[sizes.Length];
            for (int i = 0; i < r.Length; i++) r[i] = checked((int)sizes[i]);
            return r;
        }

        protected override bool Fuses(GraphFusion kind)
            => kind is GraphFusion.DeltaNetPrep or GraphFusion.GatedRmsNorm or GraphFusion.SwigluFfn or GraphFusion.RoutedExperts
                or GraphFusion.GegluRoutedExperts or GraphFusion.FullAttention or GraphFusion.HeadRotary
                || (kind == GraphFusion.QsaAttention && Capabilities.SparsePrefillSelectedCells);

        /// <summary>The delta rule's prep and the gated norm after it as one Metal kernel each
        /// (MlxNative.GraphKernels).</summary>
        protected override bool TryFused(GraphFusion kind, Tensor[] inputs, IGraphWeight[] weights, long[] ip, float[] fp, Tensor[] results)
        {
            if (kind == GraphFusion.SwigluFfn) return TrySwigluFfn(inputs[0], weights, ip, results);
            if (kind == GraphFusion.RoutedExperts) return TryRoutedExperts(inputs[0], inputs[1], weights, ip, results);
            if (kind == GraphFusion.GegluRoutedExperts) return TryGegluRoutedExperts(inputs, weights, ip, results);
            if (kind == GraphFusion.FullAttention) return TryFullAttention(inputs, fp, results);
            if (kind == GraphFusion.HeadRotary) return TryHeadRotary(inputs, ip, fp, results);
            if (kind == GraphFusion.QsaAttention) return TrySparseQsaAttention(inputs, ip, fp, results);
            foreach (Tensor t in inputs)
                if (t == null || !(t.Storage is MlxStorage) || t.ElementType != DType.Float32) return false;
            float eps = fp != null && fp.Length > 0 ? fp[0] : 1e-6f;
            var views = new MlxNative.MlxArray[inputs.Length];
            MlxNative.MlxArray[] outs = null;
            try
            {
                switch (kind)
                {
                    case GraphFusion.DeltaNetPrep:
                    {
                        int dk = (int)ip[0], kHeads = (int)ip[1], dv = (int)ip[2], vHeads = (int)ip[3];
                        Tensor window = inputs[0], qkv = inputs[1], convW = inputs[2];
                        int channels = (int)window.Sizes[0], convRows = (int)window.Sizes[^1], width = (int)convW.Sizes[^1];
                        int rows = (int)(qkv.ElementCount() / channels);
                        if (dk != dv || dk % 32 != 0 || dk > 1024 || channels != (2 * kHeads + vHeads) * dk
                            || window.ElementCount() != (long)channels * convRows || convW.ElementCount() != (long)channels * width
                            || inputs[3].ElementCount() != (long)rows * vHeads || inputs[4].ElementCount() != (long)rows * vHeads)
                            return false;
                        // The kernel reads each input in its documented 2-D (or 1-D) shape, through the view's own
                        // strides (a prompt chunk's row blocks of the packed projection are not copied).
                        int[][] shapes =
                        {
                            new[] { channels, convRows }, new[] { rows, channels }, new[] { channels, width },
                            new[] { rows, vHeads }, new[] { rows, vHeads }, new[] { vHeads }, new[] { vHeads },
                        };
                        for (int i = 0; i < inputs.Length; i++) views[i] = StridedView(inputs[i], shapes[i]);
                        outs = MlxNative.DeltaNetPrep(views[0], views[1], views[2], views[3], views[4], views[5], views[6],
                            rows, channels, convRows, width, dk, kHeads, vHeads, eps);
                        long[][] sizes =
                        {
                            new long[] { channels, convRows + rows }, new long[] { rows, kHeads, dk }, new long[] { rows, kHeads, dk },
                            new long[] { rows, vHeads, dv }, new long[] { rows, vHeads, 1 }, new long[] { rows, vHeads, 1 },
                        };
                        for (int o = 0; o < results.Length; o++) results[o] = Wrap(outs[o], sizes[o]);
                        return true;
                    }
                    case GraphFusion.GatedRmsNorm:
                    {
                        for (int i = 0; i < inputs.Length; i++) views[i] = View(inputs[i]);
                        Tensor y = inputs[0], w = inputs[2];
                        int d = (int)w.ElementCount();
                        if (d % 32 != 0 || d > 1024 || y.ElementCount() % d != 0 || inputs[1].ElementCount() != y.ElementCount())
                            return false;
                        int n = (int)(y.ElementCount() / d);
                        outs = new[] { MlxNative.GatedRmsNorm(views[0], views[1], views[2], n, d, eps, ip != null && ip.Length > 0 && ip[0] == 1) };
                        results[0] = Wrap(outs[0], y.Sizes);
                        return true;
                    }
                    default:
                        return false;
                }
            }
            finally
            {
                foreach (var v in views) MlxNative.FreeArray(v);
                if (outs != null) foreach (var o in outs) MlxNative.FreeArray(o);
            }
        }

        /// <summary>A prompt chunk's SwiGLU feed-forward in half precision (MlxQuantizedOps.TrySwiGluFfnHalf): the
        /// activations stay F16 between the three products. Fewer rows (decode, a verify) run the ops, as does a program whose
        /// products keep their activations in F32 (<see cref="TensorGraphExecutor.FloatProducts"/>).</summary>
        private bool TrySwigluFfn(Tensor x, IGraphWeight[] weights, long[] ip, Tensor[] results)
        {
            if (FloatProducts) return false;
            if (x == null || x.Storage is not MlxStorage || x.ElementType != DType.Float32 || x.ElementCount() % x.Sizes[^1] != 0)
                return false;
            bool split = ip != null && ip.Length > 0 && ip[0] == 1;
            // The biased form (ip[1] = 1) runs as its ops: the kernel has no bias terms.
            if (ip != null && ip.Length > 1 && ip[1] != 0) return false;
            IGraphWeight gate = weights[1], up = split ? weights[2] : null, down = weights[split ? 3 : 2];
            if (gate == null || down == null || (split && up == null)) return false;
            long rows = x.ElementCount() / x.Sizes[^1];
            var result = new Tensor(Allocator, DType.Float32, rows, down.Ne1);
            if (MlxQuantizedOps.TrySwiGluFfnHalf(result, x, Spec(gate), up == null ? default : Spec(up), Spec(down)))
            {
                results[0] = result;
                return true;
            }
            result.Dispose();
            return false;
        }

        private static MlxQuantizedOps.WeightSpec Spec(IGraphWeight w) => new(w.CacheKey, w.Data, w.Format, w.Ne0, w.Ne1, w.Bytes);

        /// <summary>
        /// A decode row's routed experts as legacy Qwen35Model runs them on MLX. Where every projection has a batched
        /// kernel (IQ2_XXS), the top-K and their renormalized weights stay on the device
        /// (MlxFusedOps.TryMoeRouterTopKSoftmax). Otherwise one read of the logits routes on the host, gate and up
        /// run as one batched kernel where they can, and each expert's down projection runs on its own; the weighted
        /// sum is one product either way. The region's ops sorted the logits through a delegate, summed the
        /// weights through the element-wise CPU fallback (a second sync per layer) and ran every expert as separate
        /// ops (Qwen3.6-35B-A3B UD-IQ2_XXS on an M5 Pro: 22.7 tok/s; Qwen35Model 32.7). Other shapes and weightings
        /// run the ops.
        /// </summary>
        private bool TryRoutedExperts(Tensor x, Tensor logits, IGraphWeight[] weights, long[] ip, Tensor[] results)
        {
            if (x == null || logits == null || ip == null || ip.Length < 2 || ip[1] != 1) return false;
            // Another router than the softmax top K (GraphMoeRoutingParams: a gating kind, a selection bias, given routes, a
            // weight scale, clamped experts) runs as the region's ops.
            if (ip.Length > 2) return false;
            if (x.Storage is not MlxStorage || logits.Storage is not MlxStorage || x.ElementType != DType.Float32
                || logits.ElementType != DType.Float32 || !x.IsContiguous() || !logits.IsContiguous())
                return false;
            if (weights[2] is not IGraphExpertWeights gate || weights[3] is not IGraphExpertWeights up || weights[4] is not IGraphExpertWeights down)
                return false;
            int k = (int)ip[0], hidden = (int)gate.Ne0, ff = (int)gate.Ne1, experts = (int)gate.Ne2;
            long rows = x.ElementCount() / x.Sizes[^1];
            if (rows < 1 || x.Sizes[^1] != hidden || logits.ElementCount() != rows * experts || k <= 0 || k >= experts
                || up.Ne0 != hidden || up.Ne1 != ff || down.Ne0 != ff || down.Ne1 != hidden || up.Ne2 != experts || down.Ne2 != experts)
                return false;
            // A few rows (concurrent decode rows, a verify window) route on the device where every stack runs there.
            if (rows > 1 && rows <= MaxDeviceRouteRows && OnDeviceExperts(gate) && OnDeviceExperts(up) && OnDeviceExperts(down)
                && TryDeviceRoutedExperts(x, logits, gate, up, down, null, k, gelu: false, gateUpFused: false, results))
                return true;
            if (rows > 1) return TryRoutedExpertRows(x, logits, gate, up, down, k, (int)rows, results);
            bool batchedGateUp = MlxQuantizedOps.SupportsBatchedMoeMatmul(gate.Format) && up.Format == gate.Format;
            bool batchedDown = MlxQuantizedOps.SupportsBatchedMoeMatmul(down.Format);
            // Experts in MLX's own layouts (Q4_0, Q4_K, Q8_0, ...): every product one gather_qmm over the stack, the routes on the device.
            if (!(batchedGateUp && batchedDown) && OnDeviceExperts(gate) && OnDeviceExperts(up) && OnDeviceExperts(down))
                return TryDeviceRoutedExperts(x, logits, gate, up, down, null, k, gelu: false, gateUpFused: false, results);

            Tensor x2 = null, ids = null, routeWeights = null, act = null, upOut = null, downOut = null, output = null;
            try
            {
                x2 = x.View(1, hidden);
                ids = new Tensor(Allocator, DType.Int32, k);
                routeWeights = new Tensor(Allocator, DType.Float32, 1, k);
                int[] top = null;
                if (batchedGateUp && batchedDown)
                {
                    using Tensor logits2 = logits.View(1, experts);
                    if (!MlxFusedOps.TryMoeRouterTopKSoftmax(logits2, ids, routeWeights)) return false;
                }
                else
                {
                    // The K largest logits (ties to the lower expert, as the TopK op orders them), softmax over them.
                    float[] l = logits.GetElementsAsFloat(experts);
                    top = new int[k];
                    var chosen = new bool[experts];
                    for (int j = 0; j < k; j++)
                    {
                        int best = -1;
                        for (int e = 0; e < experts; e++)
                            if (!chosen[e] && (best < 0 || l[e] > l[best])) best = e;
                        chosen[best] = true;
                        top[j] = best;
                    }
                    var w = new float[k];
                    double sum = 0;
                    for (int j = 0; j < k; j++) sum += w[j] = MathF.Exp(l[top[j]] - l[top[0]]);
                    for (int j = 0; j < k; j++) w[j] = (float)(w[j] / sum);
                    ids.SetElementsAsInt(top);
                    routeWeights.SetElementsAsFloat(w);
                }

                act = new Tensor(Allocator, DType.Float32, k, ff);
                if (!(batchedGateUp && MlxQuantizedOps.TryMoeFusedGateUpSilu(act, x2, ids, gate.CacheKey, gate.Data, gate.Bytes,
                        up.CacheKey, up.Data, up.Bytes, gate.Format, hidden, ff, experts)))
                {
                    upOut = new Tensor(Allocator, DType.Float32, k, ff);
                    if (batchedGateUp)
                    {
                        if (!MlxQuantizedOps.TryMoeMatmulBatched(act, x2, ids, gate.CacheKey, gate.Data, gate.Format, hidden, ff, experts, gate.Bytes, sharedInput: true)
                            || !MlxQuantizedOps.TryMoeMatmulBatched(upOut, x2, ids, up.CacheKey, up.Data, up.Format, hidden, ff, experts, up.Bytes, sharedInput: true))
                            return false;
                    }
                    else
                    {
                        if (top == null) return false;
                        for (int j = 0; j < k; j++)
                        {
                            CopyRow(act, j, ExpertMatMul(gate, top[j], x2));
                            CopyRow(upOut, j, ExpertMatMul(up, top[j], x2));
                        }
                    }
                    Ops.SiLUMul(act, act, upOut);
                }

                downOut = new Tensor(Allocator, DType.Float32, k, hidden);
                if (batchedDown)
                {
                    if (!MlxQuantizedOps.TryMoeMatmulBatched(downOut, act, ids, down.CacheKey, down.Data, down.Format, ff, hidden, experts, down.Bytes, sharedInput: false))
                        return false;
                }
                else
                {
                    if (top == null) return false;
                    for (int j = 0; j < k; j++)
                    {
                        using Tensor row = act.Narrow(0, j, 1);
                        CopyRow(downOut, j, ExpertMatMul(down, top[j], row));
                    }
                }
                output = new Tensor(Allocator, DType.Float32, 1, hidden);
                Ops.Fill(output, 0f);
                Ops.Addmm(output, 1.0f, output, 1.0f, routeWeights, downOut);
                results[0] = output;
                output = null;
                return true;
            }
            finally
            {
                x2?.Dispose();
                ids?.Dispose();
                routeWeights?.Dispose();
                act?.Dispose();
                upOut?.Dispose();
                downOut?.Dispose();
                output?.Dispose();
            }

            static void CopyRow(Tensor target, int row, Tensor value)
            {
                using (value)
                using (Tensor dst = target.Narrow(0, row, 1))
                    Ops.Copy(dst, value);
            }
        }

        /// <summary>A routed-expert stack this executor runs on the device with the routes' ids there: an IQ format with a
        /// batched kernel, or one of MLX's own quantized layouts (one device copy of the stack, <see cref="MlxQuantizedOps.IsStackedExpertFormat"/>).</summary>
        private bool OnDeviceExperts(IGraphExpertWeights set)
            => set.Data != IntPtr.Zero && (MlxQuantizedOps.SupportsBatchedMoeMatmul(set.Format) || ResidentStack(set));

        /// <summary>A stack in one of MLX's own layouts whose one device copy the loader made.</summary>
        private bool ResidentStack(IGraphExpertWeights set)
            => MlxQuantizedOps.IsStackedExpertFormat(set.Format)
               && MlxQuantizedOps.HasResidentExpertStack((MlxAllocator)Allocator, set.CacheKey, set.Format, set.Ne0, set.Ne1, (int)set.Ne2);

        /// <summary>One expert's product: for a stack in one of MLX's own layouts, a slice of the stack's one device copy (the
        /// members never get copies of their own beside the one the decode rows' gathered products read).</summary>
        protected override Tensor ExpertMatMul(IGraphExpertWeights weights, int expert, Tensor x)
        {
            if (!DirectProducts && weights.Data != IntPtr.Zero && ResidentStack(weights)
                && x.Storage is MlxStorage && x.ElementType == DType.Float32 && x.DimensionCount == 2)
            {
                // The members have no copies (nor host blocks) of their own: the product must take the stack's slice.
                using Tensor packed = x.IsContiguous() ? null : Ops.NewContiguous(x);
                var result = new Tensor(Allocator, DType.Float32, x.Sizes[0], weights.Ne1);
                if (MlxQuantizedOps.TryAddmmStackedExpert(result, packed ?? x, weights.CacheKey, weights.Data, weights.Format, weights.Ne0,
                        weights.Ne1, (int)weights.Ne2, weights.Bytes, expert))
                    return result;
                result.Dispose();
                throw new InvalidOperationException($"expert {expert} of a resident {weights.Ne2}-expert stack: its slice product failed");
            }
            return base.ExpertMatMul(weights, expert, x);
        }

        /// <summary>Rows a step may route on the device (decode rows of concurrent requests, a verify window): their routes run as
        /// gathered products, one each, which read an expert's matrix once a route. A prompt chunk's many routes take the host's
        /// grouping instead (<see cref="TryRoutedExpertRows"/>: each expert once over its rows).</summary>
        private const int MaxDeviceRouteRows = 16;
        private const int MaxDeviceRoutePicks = 64;

        /// <summary>
        /// The routes' products of one stack on the device: row r of the result [routes, set.Ne1] is expert ids[r]'s product with
        /// input row <paramref name="routeRows"/>[r] (null: the one input row, for every route). An IQ stack takes its batched
        /// kernel (input rows gathered per route where they are not one a route already), one of MLX's own layouts a
        /// gather_qmm; null where neither applies.
        /// </summary>
        private Tensor DeviceExpertProducts(IGraphExpertWeights set, Tensor input, Tensor ids, Tensor routeRows, bool rowPerRoute)
        {
            int routes = (int)ids.ElementCount();
            var result = new Tensor(Allocator, DType.Float32, routes, set.Ne1);
            Tensor gathered = null;
            try
            {
                bool done;
                if (MlxQuantizedOps.SupportsBatchedMoeMatmul(set.Format))
                {
                    Tensor rows = input;
                    if (routeRows != null && !rowPerRoute) rows = gathered = Ops.IndexSelect(null, input, routeRows);
                    done = MlxQuantizedOps.TryMoeMatmulBatched(result, rows, ids, set.CacheKey, set.Data, set.Format, set.Ne0, set.Ne1,
                        (int)set.Ne2, set.Bytes, sharedInput: routeRows == null);
                }
                else
                    done = MlxQuantizedOps.TryGatherExpertMatmul(result, input, routeRows, ids, set.CacheKey, set.Data, set.Format,
                        set.Ne0, set.Ne1, (int)set.Ne2, set.Bytes);
                if (done) return result;
                result.Dispose();
                return null;
            }
            finally
            {
                gathered?.Dispose();
            }
        }

        /// <summary>
        /// A narrow router's top K on the device (2..64 picks of at most 4,096 columns, <see cref="MaxDeviceRouteRows"/> rows
        /// at most): argpartition for the K largest, then those K ordered by value, largest first. Exact ties are ordered
        /// as MLX's sort leaves them. Large selections and vocabulary-wide top-1 use their own device paths.
        /// </summary>
        protected override Value TopK(Tensor x, int k, RunState run)
        {
            long cols = x.Sizes[^1], rows = x.ElementCount() / Math.Max(1, cols);
            if (DirectProducts || x.Storage is not MlxStorage || x.ElementType != DType.Float32 || !x.IsContiguous()
                || rows < 1 || rows > MaxDeviceRouteRows || k < 2 || k > MaxDeviceRoutePicks || k >= cols || cols > 4096)
                return WideTopK(x, k, run) ?? base.TopK(x, k, run);
            MlxNative.MlxArray xa = default, x2 = default, neg = default, part = default, cand = default, candI = default, candNeg = default,
                order = default, orderI = default, ids = default;
            try
            {
                xa = View(x);
                x2 = MlxNative.Reshape(xa, new[] { (int)rows, (int)cols });
                neg = MlxNative.Unary(MlxNative.MlxUnaryOp.Neg, x2);
                part = MlxNative.ArgPartitionAxis(neg, k - 1, axis: 1);
                cand = MlxNative.Slice(part, new[] { 0, 0 }, new[] { (int)rows, k }, new[] { 1, 1 });
                candI = MlxNative.Astype(cand, DType.Int32);
                candNeg = MlxNative.TakeAlongAxis(neg, candI, axis: 1);
                order = MlxNative.ArgSortAxis(candNeg, axis: 1);
                orderI = MlxNative.Astype(order, DType.Int32);
                ids = MlxNative.TakeAlongAxis(candI, orderI, axis: 1);
                var t = new Tensor(Allocator, DType.Int32, rows, k);
                ((MlxStorage)t.Storage).ReplaceDeviceArray(MlxNative.Reshape(ids, new[] { (int)rows, k }));
                return new Value { Tensor = run.Keep(t) };
            }
            finally
            {
                foreach (var a in new[] { xa, x2, neg, part, cand, candI, candNeg, order, orderI, ids }) MlxNative.FreeArray(a);
            }
        }

        /// <summary>
        /// A routed product (<see cref="GraphOp.MulMatId"/>) of up to <see cref="MaxDeviceRouteRows"/> rows with the routes read on
        /// the device: every route's product in one kernel over the stack (<see cref="DeviceExpertProducts"/>: the i-quant batched
        /// kernels, IQ4_NL included, or gather_qmm over a stack in MLX's own layout). The tensor executor read the routes back,
        /// sorted them by expert and ran one product an expert (Inkling 2 Mini on MLX: two read-backs and 16 products a layer).
        /// </summary>
        protected override Tensor TryDeviceMatMulId(IGraphExpertWeights set, Tensor b, Tensor ids, int k, int rows, RunState run)
        {
            int routes = rows * k;
            if (DirectProducts || rows < 1 || rows > MaxDeviceRouteRows || !OnDeviceExperts(set)
                || ids.Storage is not MlxStorage || ids.ElementType != DType.Int32 || ids.ElementCount() != routes
                || b.Storage is not MlxStorage || b.ElementType != DType.Float32)
                return null;
            long[] nb = Ne(b);
            bool shared = nb[1] == 1;
            if (nb[0] != set.Ne0 || nb[2] != rows || (!shared && nb[1] != k)) return null;
            Tensor idsC = ids.IsContiguous() ? ids : run.Keep(Ops.NewContiguous(ids));
            Tensor idsFlat = run.Keep(idsC.View(routes));
            Tensor bc = b.IsContiguous() ? b : run.Keep(Ops.NewContiguous(b));
            Tensor input = run.Keep(bc.View(shared ? rows : routes, set.Ne0));
            // Route r reads input row r / k (one shared row for a lone row), or its own row r.
            Tensor routeRows = null;
            if (!shared || rows > 1)
            {
                var rowOf = new int[routes];
                for (int r = 0; r < routes; r++) rowOf[r] = shared ? r / k : r;
                routeRows = run.Keep(new Tensor(Allocator, DType.Int32, routes));
                routeRows.SetElementsAsInt(rowOf);
            }
            Tensor result = DeviceExpertProducts(set, input, idsFlat, routeRows, rowPerRoute: !shared);
            if (result == null) return null;
            using (result)
                return result.View(rows, k, set.Ne1);
        }

        /// <summary>
        /// A few rows' routed experts with nothing read back (<see cref="MaxDeviceRouteRows"/> at most): each row's top K and
        /// their softmax on the device (the renormalized softmax of the K, which is what the full softmax's top K divided by their
        /// sum is), times the experts' own output scales where the family has them (<paramref name="scale"/>, Gemma 4), then the
        /// experts' products (<see cref="DeviceExpertProducts"/>): SwiGLU over separate gate and up stacks, or GeGLU over a fused
        /// gate|up stack (<paramref name="gelu"/>: gelu of the first half times the second, as GraphOp.Geglu), and each row's
        /// weighted sum. Several rows had read their routes back every layer and run one product a chosen expert (Gemma 4
        /// 26B-A4B on MLX: four concurrent requests 63 tok/s in all against one alone's 68).
        /// </summary>
        private bool TryDeviceRoutedExperts(Tensor x, Tensor logits, IGraphExpertWeights gate, IGraphExpertWeights up,
            IGraphExpertWeights down, Tensor scale, int k, bool gelu, bool gateUpFused, Tensor[] results)
        {
            int hidden = (int)down.Ne1, experts = (int)down.Ne2;
            int inDim = (int)gate.Ne0;
            int rows = checked((int)(x.ElementCount() / inDim)), routes = rows * k;
            if (rows < 1 || rows > MaxDeviceRouteRows || x.ElementCount() != (long)rows * inDim || logits.ElementCount() != (long)rows * experts)
                return false;
            var temps = new List<Tensor>();
            Tensor output = null;
            try
            {
                Tensor x2 = Temp(x.View(rows, inDim));
                Tensor ids = Temp(new Tensor(Allocator, DType.Int32, routes));
                Tensor routeWeights = Temp(new Tensor(Allocator, DType.Float32, rows, k));
                using (Tensor logits2 = logits.View(rows, experts))
                    if (!MlxFusedOps.TryMoeRouterTopKSoftmax(logits2, ids, routeWeights)) return false;
                if (scale != null)
                {
                    using Tensor table = scale.View(experts, 1);
                    Tensor picked = Temp(Ops.IndexSelect(null, table, ids));                   // [routes, 1]
                    using Tensor pickedRows = picked.View(rows, k);
                    Ops.Mul(routeWeights, routeWeights, pickedRows);
                }
                // Route r reads input row r / k (one shared row for a lone decode row); the down products take route r's own row.
                Tensor inputRows = null, ownRows = null;
                if (rows > 1)
                {
                    var rowOf = new int[routes];
                    for (int r = 0; r < routes; r++) rowOf[r] = r / k;
                    inputRows = Temp(new Tensor(Allocator, DType.Int32, routes));
                    inputRows.SetElementsAsInt(rowOf);
                }
                if (rows > 1 || !MlxQuantizedOps.SupportsBatchedMoeMatmul(down.Format))
                {
                    var order = new int[routes];
                    for (int r = 0; r < routes; r++) order[r] = r;
                    ownRows = Temp(new Tensor(Allocator, DType.Int32, routes));
                    ownRows.SetElementsAsInt(order);
                }
                Tensor act;
                if (gateUpFused)
                {
                    Tensor gateUp = DeviceExpertProducts(gate, x2, ids, inputRows, rowPerRoute: false);
                    if (gateUp == null) return false;
                    Temp(gateUp);
                    long ff = gate.Ne1 / 2;
                    using Tensor g = gateUp.Narrow(1, 0, ff);
                    using Tensor u = gateUp.Narrow(1, ff, ff);
                    act = Temp(gelu ? Ops.GELUMul(null, g, u) : Ops.SiLUMul(null, g, u));
                }
                else
                {
                    Tensor g = DeviceExpertProducts(gate, x2, ids, inputRows, rowPerRoute: false);
                    if (g == null) return false;
                    Temp(g);
                    Tensor u = DeviceExpertProducts(up, x2, ids, inputRows, rowPerRoute: false);
                    if (u == null) return false;
                    Temp(u);
                    act = Temp(gelu ? Ops.GELUMul(null, g, u) : Ops.SiLUMul(null, g, u));
                }
                if (!act.IsContiguous()) act = Temp(Ops.NewContiguous(act));
                Tensor downOut = DeviceExpertProducts(down, act, ids, ownRows ?? Temp(OwnRowsOne()), rowPerRoute: true);
                if (downOut == null) return false;
                Temp(downOut);
                if (rows == 1)
                {
                    output = new Tensor(Allocator, DType.Float32, 1, hidden);
                    Ops.Fill(output, 0f);
                    Ops.Addmm(output, 1.0f, output, 1.0f, routeWeights, downOut);
                    results[0] = output;
                }
                else
                {
                    using Tensor perRow = downOut.View(rows, k, hidden);
                    using Tensor weights3 = routeWeights.View(rows, 1, k);
                    output = new Tensor(Allocator, DType.Float32, rows, 1, hidden);
                    Ops.Fill(output, 0f);
                    Ops.AddmmBatch(output, 1.0f, output, 1.0f, weights3, perRow);
                    results[0] = output.View(rows, hidden);
                    output.Dispose();
                }
                output = null;
                return true;
            }
            finally
            {
                output?.Dispose();
                foreach (Tensor t in temps) t.Dispose();
            }

            Tensor OwnRowsOne()
            {
                // A lone decode row's down products over an IQ stack: its batched kernel reads input row j for route j.
                var order = new int[routes];
                for (int r = 0; r < routes; r++) order[r] = r;
                var t = new Tensor(Allocator, DType.Int32, routes);
                t.SetElementsAsInt(order);
                return t;
            }

            Tensor Temp(Tensor t)
            {
                temps.Add(t);
                return t;
            }
        }

        /// <summary>
        /// Gemma 4's routed experts (<see cref="GraphFusion.GegluRoutedExperts"/>: the router's softmax, the top K renormalized
        /// and times the per-expert output scale, GeGLU over the fused gate|up stack, the down products' weighted sum) for decode
        /// rows and verify windows on the device (<see cref="TryDeviceRoutedExperts"/>). The region's ops had read the routes
        /// back every layer and run each chosen expert as products of its own (Gemma 4 26B-A4B on MLX: 31 tok/s against
        /// ggml_metal's 79). A prompt chunk runs the region's ops, whose products take the stack's slices (<see cref="ExpertMatMul"/>).
        /// </summary>
        private bool TryGegluRoutedExperts(Tensor[] inputs, IGraphWeight[] weights, long[] ip, Tensor[] results)
        {
            if (ip == null || ip.Length < 2) return false;
            if (weights[2] is not IGraphExpertWeights gateUp || weights[3] is not IGraphExpertWeights down) return false;
            Tensor x = inputs[0], logits = inputs[1], scale = ip[1] != 0 && inputs.Length > 4 ? inputs[4] : null;
            if (x?.Storage is not MlxStorage || logits?.Storage is not MlxStorage || x.ElementType != DType.Float32
                || logits.ElementType != DType.Float32 || !x.IsContiguous() || !logits.IsContiguous()
                || (ip[1] != 0 && (scale?.Storage is not MlxStorage || scale.ElementType != DType.Float32 || !scale.IsContiguous())))
                return false;
            int k = (int)ip[0], hidden = (int)gateUp.Ne0, experts = (int)gateUp.Ne2;
            long ff = gateUp.Ne1 / 2, rows = x.ElementCount() / hidden;
            if (rows < 1 || rows > MaxDeviceRouteRows || x.ElementCount() != rows * hidden || logits.ElementCount() != rows * experts
                || k <= 0 || k >= experts || gateUp.Ne1 != 2 * ff || down.Ne0 != ff || down.Ne1 != hidden || down.Ne2 != experts
                || (scale != null && scale.ElementCount() < experts) || !OnDeviceExperts(gateUp) || !OnDeviceExperts(down))
                return false;
            return TryDeviceRoutedExperts(x, logits, gateUp, gateUp, down, scale, k, gelu: true, gateUpFused: true, results);
        }

        /// <summary>
        /// Several rows' routed experts (a prompt chunk, a verify window): one read of the logits routes every row on
        /// the host, each expert used runs its SwiGLU feed-forward once over the rows that chose it (gathered), and
        /// the routed weights sum each row's K outputs in one batched product. The region's ops regrouped the rows
        /// for each of the three products, summed the weights through the CPU fallback and added the K outputs one
        /// view at a time.
        /// </summary>
        private bool TryRoutedExpertRows(Tensor x, Tensor logits, IGraphExpertWeights gate, IGraphExpertWeights up,
            IGraphExpertWeights down, int k, int rows, Tensor[] results)
        {
            int hidden = (int)gate.Ne0, experts = (int)gate.Ne2;
            float[] l = logits.GetElementsAsFloat(rows * experts);
            var ids = new int[rows * k];
            var w = new float[rows * k];
            var chosen = new bool[experts];
            for (int r = 0; r < rows; r++)
            {
                int b = r * experts;
                Array.Clear(chosen);
                for (int j = 0; j < k; j++)
                {
                    int best = -1;
                    for (int e = 0; e < experts; e++)
                        if (!chosen[e] && (best < 0 || l[b + e] > l[b + best])) best = e;
                    chosen[best] = true;
                    ids[r * k + j] = best;
                }
                double sum = 0;
                float top = l[b + ids[r * k]];
                for (int j = 0; j < k; j++) sum += w[r * k + j] = MathF.Exp(l[b + ids[r * k + j]] - top);
                for (int j = 0; j < k; j++) w[r * k + j] = (float)(w[r * k + j] / sum);
            }

            if (TrySortedExpertPrefill(x, ids, w, gate, up, down, k, rows, results)) return true;

            // Slots (row * k + j) grouped by expert; the pieces come back in that order and are put back in slot order.
            var byExpert = new List<int>[experts];
            for (int s = 0; s < rows * k; s++) (byExpert[ids[s]] ??= new List<int>()).Add(s);
            var pieces = new List<Tensor>();
            var inverse = new int[rows * k];
            var temps = new List<Tensor>();
            Tensor x2 = null, sorted = null, slotOrder = null, routeWeights = null, output = null;
            try
            {
                x2 = x.View(rows, hidden);
                int at = 0;
                for (int e = 0; e < experts; e++)
                {
                    if (byExpert[e] == null) continue;
                    int[] slots = byExpert[e].ToArray();
                    var sourceRows = new int[slots.Length];
                    for (int i = 0; i < slots.Length; i++) sourceRows[i] = slots[i] / k;
                    Tensor idx = Temp(new Tensor(Allocator, DType.Int32, sourceRows.Length));
                    idx.SetElementsAsInt(sourceRows);
                    Tensor xs = Temp(Ops.IndexSelect(null, x2, idx));
                    Tensor g = Temp(ExpertMatMul(gate, e, xs));
                    Tensor u = Temp(ExpertMatMul(up, e, xs));
                    Ops.SiLUMul(g, g, u);
                    pieces.Add(Temp(ExpertMatMul(down, e, g)));
                    foreach (int slot in slots) inverse[slot] = at++;
                }
                sorted = pieces.Count == 1 ? pieces[0] : Temp(Ops.Concat(null, 0, pieces.ToArray()));
                Tensor order = Temp(new Tensor(Allocator, DType.Int32, inverse.Length));
                order.SetElementsAsInt(inverse);
                slotOrder = Temp(Ops.IndexSelect(null, sorted, order));                     // [rows * k, hidden]
                using Tensor perRow = slotOrder.View(rows, k, hidden);
                routeWeights = Temp(new Tensor(Allocator, DType.Float32, rows, 1, k));
                routeWeights.SetElementsAsFloat(w);
                output = new Tensor(Allocator, DType.Float32, rows, 1, hidden);
                Ops.Fill(output, 0f);
                Ops.AddmmBatch(output, 1.0f, output, 1.0f, routeWeights, perRow);
                results[0] = output.View(rows, hidden);
                return true;
            }
            finally
            {
                x2?.Dispose();
                output?.Dispose();
                foreach (Tensor t in temps) t.Dispose();
            }

            Tensor Temp(Tensor t)
            {
                temps.Add(t);
                return t;
            }
        }

        /// <summary>A view of <paramref name="t"/> in <paramref name="shape"/> (its own extents with leading ones
        /// dropped) over its strides, or a reshape where its layout is not of that shape.</summary>
        private static MlxNative.MlxArray StridedView(Tensor t, int[] shape)
        {
            var sizes = new List<long>();
            var strides = new List<long>();
            for (int d = 0; d < t.DimensionCount; d++)
            {
                if (t.Sizes[d] == 1) continue;
                sizes.Add(t.Sizes[d]);
                strides.Add(t.Strides[d]);
            }
            bool same = sizes.Count <= shape.Length;
            for (int d = 0, k = shape.Length - sizes.Count; same && d < sizes.Count; d++) same = sizes[d] == shape[k + d];
            if (same)
            {
                var full = new long[shape.Length];
                for (int d = shape.Length - 1, k = sizes.Count - 1; d >= 0; d--, k--)
                    full[d] = k >= 0 ? strides[k] : (d + 1 < shape.Length ? full[d + 1] * shape[d + 1] : 1);
                return ((MlxStorage)t.Storage).CreateArrayView(shape, full, t.StorageOffset);
            }
            MlxNative.MlxArray view = View(t);
            try { return MlxNative.Reshape(view, shape); }
            finally { MlxNative.FreeArray(view); }
        }

        /// <summary>An aliased result (a verify window's [outputs | states] into the request's buffer) is adopted
        /// by the leaf's storage as views of the result's arrays: no copy.</summary>
        protected override bool TryAlias(Tensor result, Tensor leaf, long offsetBytes)
        {
            if (!(result.Storage is MlxStorage source && leaf.Storage is MlxStorage target) || ReferenceEquals(source, target)
                || result.ElementType != DType.Float32 || leaf.ElementType != DType.Float32 || !result.IsContiguous()
                || offsetBytes % sizeof(float) != 0)
                return false;
            long offset = leaf.StorageOffset + offsetBytes / sizeof(float), n = result.ElementCount();
            if (offset < 0 || offset + n > target.ElementCount) return false;
            target.AdoptRange(offset, source.FlatRange(result.StorageOffset, n));
            return true;
        }

        /// <summary>A copy over a whole contiguous tensor (a recurrent state's update) takes the source's
        /// array: MLX arrays are immutable, so the destination reads the same bytes with no copy.</summary>
        protected override void CopyInto(Tensor dst, Tensor src)
        {
            if (dst.Storage is MlxStorage target && src.Storage is MlxStorage source && !ReferenceEquals(target, source)
                && dst.ElementType == src.ElementType && dst.StorageOffset == 0 && dst.ElementCount() == target.ElementCount
                && dst.IsContiguous() && src.IsContiguous() && src.ElementCount() == dst.ElementCount())
            {
                target.ReplaceDeviceArray(source.CreateArrayView(new[] { checked((int)src.ElementCount()) }, new[] { 1L }, src.StorageOffset));
                return;
            }
            base.CopyInto(dst, src);
        }

        /// <summary>MLX ops run on its worker thread: the whole plan runs there, so its ops do not hop.</summary>
        protected override bool OnBackendThread(Func<bool> run) => MlxWorker.Shared.Invoke(run);

        /// <summary>MLX ops take strided array views.</summary>
        protected override bool KernelsReadStridedViews => true;

        /// <summary>MLX's per-row rotary offsets are added to an unsigned row index in its kernel (rope.metal at the pinned MLX):
        /// a negative position (DeepSeek's inverse rotary) turns by about 4e9 times its frequency, so those rows rotate at |p|
        /// between sign flips (TensorGraphExecutor.RopeNegated).</summary>
        protected override bool RopeTakesNegativePositions => false;

        /// <summary>Layers per asynchronous evaluation: the GPU runs them while later layers are built
        /// (the per-op runtime's measured cadence: Qwen3.5-0.8B 191 tok/s at 4 vs 183 at 8).</summary>
        private const int EvalEveryLayers = 4;

        protected override void AtBoundary(Tensor value, int index, int count)
        {
            if (index % EvalEveryLayers == 0 && index != count)
                MlxFusedOps.TryAsyncEvaluate(value);
        }

        /// <summary>The work so far runs to completion before the next unit is built: running ahead, MiniMax-H3's vision tower
        /// (27 blocks over 1,584 to 9,408 patches, M5 Pro) held 0.4-1.5 GB more of its blocks' temporaries and widened BF16
        /// weights in flight, at the same speed.</summary>
        protected override void AtWaitingBoundary(Tensor value, int index)
        {
            if (MlxFusedOps.TryAsyncEvaluate(value)) MlxNative.Synchronize();
        }

        /// <summary>A dense product whose operands the program keeps in F32 (GraphProductPrecision.F32Operands): without M5's TF32
        /// rounding (MlxExactOps.TryMatmulTransposedKeepingF32); whose input it asks rounded to the nearest TF32 value
        /// (GraphProductPrecision.NearestTf32Operands): MlxExactOps.TryMatmulTransposedNearestTf32; else MLX's GEMM.</summary>
        protected override void DenseProduct(Tensor result, Tensor rows, Tensor weight)
        {
            if (ProductOperandsF32Requested && MlxExactOps.TryMatmulTransposedKeepingF32(result, rows, weight)) return;
            if (ProductOperandsNearestTf32Requested && MlxExactOps.TryMatmulTransposedNearestTf32(result, rows, weight)) return;
            base.DenseProduct(result, rows, weight);
        }

        protected override Tensor QuantizedMatMul(IGraphWeight weight, Tensor x)
        {
            if (DirectProducts) return DirectProduct(weight, x);
            // A product whose operands the program keeps in F32 (GraphProductPrecision.F32Operands): without M5's TF32 rounding
            // (a float weight's three-GEMM split, an affine weight's product on MLX's F32 SIMD kernel).
            if (ProductOperandsF32Requested)
            {
                var exact = new Tensor(Allocator, DType.Float32, x.Sizes[0], weight.Ne1);
                if (MlxQuantizedOps.IsFloatWeightType(weight.Format)
                        ? MlxQuantizedOps.TryAddmmFloatWeight(exact, x, weight.CacheKey, weight.Data, weight.Format, weight.Ne0,
                            weight.Ne1, weight.Bytes, floatActivations: true, exactFloat32: true)
                        : MlxQuantizedOps.CanPreloadQuantizedType(weight.Format)
                          && MlxQuantizedOps.TryAddmmQuantizedToFloat32(exact, x, weight.CacheKey, weight.Data, weight.Format,
                              weight.Ne0, weight.Ne1, weight.Bytes, preserveFloat32: true, exactFloat32: true))
                    return exact;
                exact.Dispose();
            }
            // A float weight's product whose input the program asks rounded to the nearest TF32 value
            // (GraphProductPrecision.NearestTf32Operands).
            if (ProductOperandsNearestTf32Requested && MlxQuantizedOps.IsFloatWeightType(weight.Format))
            {
                var rounded = new Tensor(Allocator, DType.Float32, x.Sizes[0], weight.Ne1);
                if (MlxQuantizedOps.TryAddmmFloatWeight(rounded, x, weight.CacheKey, weight.Data, weight.Format, weight.Ne0, weight.Ne1,
                        weight.Bytes, floatActivations: true, nearestTf32: true))
                    return rounded;
                rounded.Dispose();
            }
            if (FloatProducts) return FloatProduct(weight, x);
            var result = new Tensor(Allocator, DType.Float32, x.Sizes[0], weight.Ne1);
            // Unquantized F32/F16/BF16 weights on the device as their own bytes (a matrix-vector kernel for decode rows, MLX's
            // GEMM above); MLX's quantized kernels; else (Q2_K, Q3_K) the raw weight dequantized to exact F32.
            if (MlxQuantizedOps.TryAddmmFloatWeight(result, x, weight.CacheKey, weight.Data, weight.Format, weight.Ne0, weight.Ne1, weight.Bytes)
                || MlxQuantizedOps.TryAddmmQuantizedToFloat32(result, x, weight.CacheKey, weight.Data, weight.Format,
                    weight.Ne0, weight.Ne1, weight.Bytes)
                || (MlxQuantizedOps.CanPreloadDirectFloatType(weight.Format)
                    && MlxQuantizedOps.TryAddmmDirectFloat32(result, x, weight.CacheKey, weight.Data, weight.Format,
                        weight.Ne0, weight.Ne1, weight.Bytes)))
                return result;
            result.Dispose();
            ReportHostProduct(weight);
            return HostProduct(weight, x, $"MLX has no product for GGML type {weight.Format} ([{weight.Ne1} x {weight.Ne0}])");
        }

        /// <summary>
        /// A product of a program whose products keep their activations in F32 (<see cref="TensorGraphExecutor.FloatProducts"/>):
        /// a weight MLX holds compressed on its F32-activation route (<see cref="MlxQuantizedOps.TryAddmmDirectFloat32"/>: the
        /// affine parameters widened to F32, Q2_K and Q3_K dequantized to exact F32 a slice at a time), an F32, F16 or BF16
        /// weight on MLX's GEMM over F32 values. The routes above round the activations to half from
        /// <see cref="MlxQuantizedOps.HalfMatmulMinRows"/> rows on (and an F16 weight's GEMM computes in half), which a
        /// MiniMax-H3 denoiser step does not survive: its feed-forward outputs pass F16's 65504 and the step was NaN.
        /// </summary>
        private Tensor FloatProduct(IGraphWeight weight, Tensor x)
        {
            var result = new Tensor(Allocator, DType.Float32, x.Sizes[0], weight.Ne1);
            if (MlxQuantizedOps.IsFloatWeightType(weight.Format)
                    ? MlxQuantizedOps.TryAddmmFloatWeight(result, x, weight.CacheKey, weight.Data, weight.Format, weight.Ne0, weight.Ne1,
                        weight.Bytes, floatActivations: true)
                    : MlxQuantizedOps.CanPreloadDirectFloatType(weight.Format)
                      && MlxQuantizedOps.TryAddmmDirectFloat32(result, x, weight.CacheKey, weight.Data, weight.Format, weight.Ne0,
                          weight.Ne1, weight.Bytes))
                return result;
            result.Dispose();
            ReportHostProduct(weight);
            return HostProduct(weight, x, $"MLX has no F32-activation product for GGML type {weight.Format} ([{weight.Ne1} x {weight.Ne0}])");
        }

        /// <summary>
        /// Rows of a quantized table by ids (a block drafter's selector codebooks, a per-layer token table): the host's exact
        /// dequantization where the weight keeps its host blocks, else MLX's resident copy of it. The loader releases the host
        /// blocks of every format MLX repacks (Q8_0, Q4_K, ...), so the default host gather had nothing to read and the step
        /// failed; the repacked copy's rows are its affine values (Q8_0: within the F16 bias's rounding of the blocks').
        /// </summary>
        protected override Tensor QuantizedRows(IGraphWeight weight, long firstRow, Value ids, RunState run)
        {
            if (weight.Data == IntPtr.Zero && firstRow == 0 && weight.Ne2 <= 1 && MlxQuantizedOps.CanPreloadQuantizedType(weight.Format))
            {
                Tensor index = ids.Tensor is { Storage: MlxStorage } t && t.ElementType == DType.Int32 && t.IsContiguous() ? t : null;
                Tensor owned = null;
                if (index == null)
                {
                    int[] host = Ints(ids);
                    foreach (int id in host)
                        if (id < 0 || id >= weight.Ne1)
                            throw new InvalidOperationException($"get_rows index {id} outside the weight's {weight.Ne1} rows");
                    owned = index = new Tensor(Allocator, DType.Int32, host.Length);
                    index.SetElementsAsInt(host);
                }
                Tensor flat = null, result = null;
                try
                {
                    flat = index.DimensionCount == 1 ? null : index.View(index.ElementCount());
                    result = new Tensor(Allocator, DType.Float32, index.ElementCount(), weight.Ne0);
                    if (MlxQuantizedOps.TryGetRowsQuantizedToFloat32(result, weight.CacheKey, weight.Data, weight.Format,
                            weight.Ne0, weight.Ne1, weight.Bytes, flat ?? index))
                    {
                        Tensor done = result;
                        result = null;
                        return done;
                    }
                }
                finally
                {
                    result?.Dispose();
                    flat?.Dispose();
                    owned?.Dispose();
                }
            }
            return base.QuantizedRows(weight, firstRow, ids, run);
        }

        // The F32 weights of direct products (DirectLinear's own MLX copies), by host address; Invalidate drops one.
        private readonly Dictionary<IntPtr, Tensor> _directF32 = new();

        /// <summary>
        /// A product as DirectLinear runs it on MLX (<see cref="TensorGraphExecutor.DirectProducts"/>): a weight MLX holds compressed
        /// on the direct F32 product (<see cref="MlxQuantizedOps.TryAddmmDirectFloat32"/>: F32 activations, Q2_K, Q3_K and BF16
        /// widened exactly a slice at a time), an F32 weight (a LoRA factor) on MLX's GEMM over its values. Any other weight is an
        /// error: another route would change the numbers without a word.
        /// </summary>
        private Tensor DirectProduct(IGraphWeight weight, Tensor x)
        {
            BeforeDirectProduct?.Invoke(weight);
            var result = new Tensor(Allocator, DType.Float32, x.Sizes[0], weight.Ne1);
            try
            {
                if (!weight.ExactProducts && weight.Format != GraphFormat.F32 && MlxQuantizedOps.CanPreloadDirectFloatType(weight.Format))
                {
                    MlxQuantizedOps.PreloadDirectFloatWeight((MlxAllocator)Allocator, weight.CacheKey, weight.Data, weight.Format,
                        weight.Ne0, weight.Ne1, weight.Bytes);
                    if (MlxQuantizedOps.TryAddmmDirectFloat32(result, x, weight.CacheKey, weight.Data, weight.Format, weight.Ne0, weight.Ne1, weight.Bytes))
                        return result;
                    throw new InvalidOperationException($"MLX direct F32 product failed (type {weight.Format}, [{x.Sizes[0]},{weight.Ne0}]x[{weight.Ne0},{weight.Ne1}]).");
                }
                if (weight.Format != GraphFormat.F32 || weight.Bytes != weight.Ne0 * weight.Ne1 * sizeof(float))
                    throw new NotSupportedException($"MLX's direct products take compressed weights and F32 ones, not format {weight.Format}.");
                Tensor values;
                lock (_directF32)
                    if (!_directF32.TryGetValue(weight.Data, out values))
                    {
                        var host = new float[weight.Ne0 * weight.Ne1];
                        System.Runtime.InteropServices.Marshal.Copy(weight.Data, host, 0, host.Length);
                        values = new Tensor(Allocator, DType.Float32, weight.Ne1, weight.Ne0);
                        values.SetElementsAsFloat(host);
                        _directF32[weight.Data] = values;
                    }
                using Tensor transposed = values.Transpose();
                Ops.Addmm(result, 0f, result, 1f, x, transposed);
                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }

        /// <summary>Drops the F32 copy a direct product made of the weight at <paramref name="data"/>.</summary>
        public override void Invalidate(IntPtr data)
        {
            base.Invalidate(data);
            lock (_directF32)
                if (_directF32.Remove(data, out Tensor t)) t.Dispose();
        }

        /// <summary><see cref="GraphFusion.FullAttention"/> on MLX's fused scaled-dot-product attention over the token-major heads,
        /// as the direct MLX engines attended (Ops.ScaledDotProductAttention, no mask), then its head gates in place where the
        /// region has them (sigmoid, the scale, a broadcast multiply).</summary>
        private bool TryFullAttention(Tensor[] inputs, float[] fp, Tensor[] results)
        {
            if (inputs.Length is not (3 or 4) || fp == null || fp.Length < (inputs.Length == 4 ? 2 : 1) || results.Length < 1) return false;
            Tensor q = inputs[0], k = inputs[1], v = inputs[2], logits = inputs.Length == 4 ? inputs[3] : null;
            if (q == null || k == null || v == null || q.DimensionCount != 3 || k.DimensionCount != 3 || v.DimensionCount != 3
                || !(q.Storage is MlxStorage && k.Storage is MlxStorage && v.Storage is MlxStorage)
                || q.ElementType != DType.Float32 || k.ElementType != DType.Float32 || v.ElementType != DType.Float32
                || !q.IsContiguous() || !k.IsContiguous() || !v.IsContiguous())
                return false;
            long sq = q.Sizes[0], sk = k.Sizes[0], heads = q.Sizes[1], hd = q.Sizes[2];
            if (k.Sizes[1] != heads || v.Sizes[1] != heads || k.Sizes[2] != hd || v.Sizes[2] != hd || v.Sizes[0] != sk
                || (logits != null && (logits.ElementType != DType.Float32 || logits.ElementCount() != sq * heads)))
                return false;
            var output = new Tensor(Allocator, DType.Float32, sq, heads * hd);
            try
            {
                using (Tensor q4 = q.View(1, sq, heads, hd), k4 = k.View(1, sk, heads, hd), v4 = v.View(1, sk, heads, hd))
                using (Tensor o4 = output.View(1, sq, heads, hd))
                    Ops.ScaledDotProductAttention(o4, q4, k4, v4, null, fp[0]);
                if (logits != null)
                {
                    using Tensor lc = logits.IsContiguous() ? logits.CopyRef() : Ops.NewContiguous(logits);
                    using Tensor l2 = lc.View(sq, heads);
                    GateHeads(output, l2, (int)heads, fp[1], contiguousGates: false);
                }
            }
            catch
            {
                output.Dispose();
                throw;
            }
            results[0] = output;
            return true;
        }

        /// <summary><see cref="GraphFusion.HeadRotary"/> on MLX's fused NeoX rotary kernel, each token and head a row of its own table,
        /// as the direct MLX engines rotated per-head tables (MlxFusedOps.TryNeoXRoPEFlatInPlace), in place on the RMS norm's result
        /// where the region norms first, else on a copy of x.</summary>
        private bool TryHeadRotary(Tensor[] inputs, long[] ip, float[] fp, Tensor[] results)
        {
            bool normed = ip is { Length: > 0 } && ip[0] == 1;
            if (inputs.Length != (normed ? 4 : 3) || results.Length < 1 || (normed && (fp == null || fp.Length < 1))) return false;
            Tensor x = inputs[0], cos = inputs[1], sin = inputs[2], weight = normed ? inputs[3] : null;
            if (x == null || cos == null || sin == null || !(x.Storage is MlxStorage) || x.ElementType != DType.Float32 || !x.IsContiguous()
                || cos.ElementType != DType.Float32 || sin.ElementType != DType.Float32 || cos.DimensionCount < 2)
                return false;
            long tokens = x.Sizes[0], width = x.ElementCount() / Math.Max(1, tokens);
            long heads = cos.Sizes[^2], d = 2 * (cos.ElementCount() / Math.Max(1, tokens)) / Math.Max(1, heads);
            if (tokens <= 0 || heads <= 0 || d % 2 != 0 || heads * d != width || sin.ElementCount() != cos.ElementCount()
                || tokens * heads > int.MaxValue || (weight != null && weight.ElementCount() != width))
                return false;
            using Tensor x2 = x.View(tokens, width);
            Tensor y;
            if (weight != null)
            {
                using Tensor w = weight.View(width);
                y = Ops.RMSNorm(null, x2, w, null, fp[0]);
            }
            else y = Ops.NewContiguous(x2);
            try
            {
                long rows = tokens * heads, half = d / 2;
                using Tensor flat = y.View(rows, d), c = cos.View(rows * half), s = sin.View(rows * half);
                if (!MlxFusedOps.TryNeoXRoPEFlatInPlace(flat, c, s, 1, (int)rows, (int)d, (int)half))
                {
                    y.Dispose();
                    return false;
                }
                results[0] = y.View(tokens, heads, d);
            }
            finally
            {
                y.Dispose();
            }
            return true;
        }

        private readonly System.Collections.Generic.HashSet<int> _hostProductFormats = new();

        /// <summary>A product MLX has no kernel for runs on the host CPU (TensorGraphExecutor.HostProduct): said once per
        /// weight format, with what it costs.</summary>
        private void ReportHostProduct(IGraphWeight weight)
        {
            lock (_hostProductFormats)
                if (!_hostProductFormats.Add(weight.Format)) return;
            string format = Enum.IsDefined(typeof(TensorSharp.Runtime.GgmlTensorType), (uint)weight.Format)
                ? ((TensorSharp.Runtime.GgmlTensorType)weight.Format).ToString() : $"GGML type {weight.Format}";
            Console.Error.WriteLine($"[mlx] {format} weights have no MLX product: their products run on the host CPU instead " +
                $"(first: [{weight.Ne1} x {weight.Ne0}]), copying activations off the device and back for each one; " +
                "expect them to dominate the step's time.");
        }

        /// <summary>MLX's fused attention (GQA native) over the K/V views as they are: q is cast to the
        /// cache's type, a causal or empty mask runs as MLX's own mode (keys before the floor left out
        /// of the view), any other mask as an array. The output [1, heads, nq, dv] is transposed to
        /// ggml's [nq, heads, dv].</summary>
        protected override Tensor FlashAttention(Tensor q, Tensor k, Tensor v, AttentionMask mask, float scale,
            CacheWindow kWindow, CacheWindow vWindow, bool promptChunk)
        {
            if (!(q.Storage is MlxStorage && k.Storage is MlxStorage && v.Storage is MlxStorage)
                || k.ElementType != v.ElementType || q.ElementType != DType.Float32
                || (k.ElementType != DType.Float32 && k.ElementType != DType.Float16))
                return base.FlashAttention(q, k, v, mask, scale, kWindow, vWindow, promptChunk);
            long heads = q.Sizes[0], nq = q.Sizes[1], dv = v.Sizes[2];
            int floor = mask.Floor;
            using Tensor kv = floor > 0 ? k.Narrow(1, floor, k.Sizes[1] - floor) : null;
            using Tensor vv = floor > 0 ? v.Narrow(1, floor, v.Sizes[1] - floor) : null;
            Tensor keys = kv ?? k, values = vv ?? v;
            DType cache = k.ElementType;
            MlxNative.MlxArray qa = default, qt = default, ka = default, va = default, ma = default, mt = default;
            MlxNative.MlxArray att = default, rows = default, typed = default, flat = default;
            try
            {
                qa = Head4(q);
                ka = Head4(keys);
                va = Head4(values);
                MlxNative.MlxArray query = qa;
                if (cache != DType.Float32) query = qt = MlxNative.Astype(qa, cache);
                string mode = mask.Pattern switch
                {
                    MaskPattern.None => string.Empty,
                    MaskPattern.Causal => nq == 1 ? string.Empty : "causal",
                    _ => "array",
                };
                if (mask.Pattern == MaskPattern.Explicit)
                {
                    ma = ((MlxStorage)mask.Tensor.Storage).CreateArrayView(new[] { 1, 1, (int)nq, (int)mask.Tensor.Sizes[1] },
                        new[] { 0L, 0L, mask.Tensor.Strides[0], mask.Tensor.Strides[1] }, mask.Tensor.StorageOffset);
                    if (cache != DType.Float32) mt = MlxNative.Astype(ma, cache);
                }
                // Attention the program asked to keep in F32 (GraphAttentionPrecision.ExactF32) where MLX's F32 GEMM rounds to TF32:
                // unchanged upstream MLX runs F32 full attention (more than 8 query rows) of 64-, 96-, 128- and 256-wide heads on
                // M5's TF32 path and of 72-, 80- and 192-wide heads on its F32 SIMD kernels; its vector kernels (8 rows or fewer)
                // take 64, 96, 128, 192 and 256 in F32; any other width falls back to its unfused ops, whose GEMMs round. The head is
                // padded with zero channels to the next SIMD width (the scores and the first dv output channels are unchanged), the
                // fused kernel forced, the output cropped back.
                int exactWidth = cache == DType.Float32 && dv == q.Sizes[2] && dv == keys.Sizes[2]
                    && AttentionPrecisionRequested == GraphAttentionPrecision.ExactF32 && MlxQuantizedOps.F32GemmRoundsOperands
                    ? ExactAttentionWidth((int)dv, nq > 8)
                    : 0;
                if (exactWidth > 0)
                {
                    att = PaddedHeadAttention(query, ka, va, scale, mode, mt.IsValid ? mt : ma, exactWidth, (int)dv,
                        new[] { 1, (int)heads, (int)nq }, new[] { 1, (int)keys.Sizes[0], (int)keys.Sizes[1] });
                }
                else
                    att = MlxNative.FastScaledDotProductAttention(query, ka, va, scale, mode, mt.IsValid ? mt : ma);
                rows = MlxNative.Transpose(att, new[] { 0, 2, 1, 3 });
                typed = cache != DType.Float32 ? MlxNative.Astype(rows, DType.Float32) : MlxNative.Contiguous(rows);
                flat = MlxNative.Reshape(typed, new[] { (int)nq, (int)heads, (int)dv });
                var result = new Tensor(Allocator, DType.Float32, nq, heads, dv);
                ((MlxStorage)result.Storage).ReplaceDeviceArray(flat);
                flat = default;
                return result;
            }
            finally
            {
                foreach (var a in new[] { qa, qt, ka, va, ma, mt, att, rows, typed, flat }) MlxNative.FreeArray(a);
            }
        }

        /// <summary>The vision rotary's rotation in one Metal pass (MlxNative.VisionRotary) where its operands are MLX F32 tensors.</summary>
        protected override Tensor ApplyVisionRotary(Tensor x3, Tensor cos, Tensor sin, int dims, RunState run)
        {
            if (x3.Storage is not MlxStorage xs || cos.Storage is not MlxStorage cs || sin.Storage is not MlxStorage ss
                || x3.ElementType != DType.Float32 || cos.ElementType != DType.Float32 || sin.ElementType != DType.Float32
                || !x3.IsContiguous() || !cos.IsContiguous() || !sin.IsContiguous() || 2 * dims != x3.Sizes[2])
                return base.ApplyVisionRotary(x3, cos, sin, dims, run);
            int tokens = (int)x3.Sizes[0], heads = (int)x3.Sizes[1], d = (int)x3.Sizes[2];
            var result = new Tensor(Allocator, DType.Float32, tokens, heads, d);
            MlxWorker.Shared.Invoke(() =>
            {
                MlxNative.MlxArray x = default, c = default, s = default, y = default;
                try
                {
                    x = xs.CreateArrayView(x3);
                    c = cs.CreateArrayView(new[] { tokens, d }, new[] { (long)d, 1L }, cos.StorageOffset);
                    s = ss.CreateArrayView(new[] { tokens, d }, new[] { (long)d, 1L }, sin.StorageOffset);
                    y = MlxNative.VisionRotary(x, c, s, tokens, heads, d);
                    ((MlxStorage)result.Storage).ReplaceDeviceArray(y);
                    y = default;
                }
                finally { MlxNative.FreeArray(x); MlxNative.FreeArray(c); MlxNative.FreeArray(s); MlxNative.FreeArray(y); }
            });
            return result;
        }

        /// <summary>The head width MLX's F32 SIMD attention kernels take at or above <paramref name="d"/> (0: none).</summary>
        private static int ExactAttentionWidth(int d, bool fullAttention)
        {
            foreach (int width in fullAttention ? stackalloc[] { 72, 80, 192 } : stackalloc[] { 64, 96, 128, 192, 256 })
                if (d <= width) return width;
            return 0;
        }

        /// <summary>MLX's fused attention over q, k, v [1, h, n, d] padded with zero channels to <paramref name="width"/> (where
        /// it is wider), cropped back to [1, h, nq, <paramref name="dv"/>].</summary>
        private static MlxNative.MlxArray PaddedHeadAttention(MlxNative.MlxArray q, MlxNative.MlxArray k, MlxNative.MlxArray v,
            float scale, string mode, MlxNative.MlxArray mask, int width, int dv, int[] qShape, int[] kShape)
        {
            var arrays = new List<MlxNative.MlxArray>();
            try
            {
                MlxNative.MlxArray Pad(MlxNative.MlxArray x, int[] shape)
                {
                    MlxNative.MlxArray zeros = MlxNative.Full(new[] { shape[0], shape[1], shape[2], width - dv }, 0f, DType.Float32);
                    arrays.Add(zeros);
                    MlxNative.MlxArray padded = MlxNative.ConcatenateAxis(x, zeros, 3);
                    arrays.Add(padded);
                    return padded;
                }
                if (width == dv) return MlxNative.FastScaledDotProductAttention(q, k, v, scale, mode, mask, forceFused: true);
                MlxNative.MlxArray qp = Pad(q, qShape), kp = Pad(k, kShape), vp = Pad(v, kShape);
                MlxNative.MlxArray full = MlxNative.FastScaledDotProductAttention(qp, kp, vp, scale, mode, mask, forceFused: true);
                arrays.Add(full);
                return MlxNative.Slice(full, new[] { 0, 0, 0, 0 }, new[] { qShape[0], qShape[1], qShape[2], dv }, new[] { 1, 1, 1, 1 });
            }
            finally
            {
                foreach (MlxNative.MlxArray a in arrays) MlxNative.FreeArray(a);
            }
        }

        /// <summary>[h, n, d] (any strides) as an MLX view [1, h, n, d].</summary>
        private static MlxNative.MlxArray Head4(Tensor t)
            => ((MlxStorage)t.Storage).CreateArrayView(new[] { 1, (int)t.Sizes[0], (int)t.Sizes[1], (int)t.Sizes[2] },
                new[] { t.Strides[0] * t.Sizes[0], t.Strides[0], t.Strides[1], t.Strides[2] }, t.StorageOffset);

        /// <summary>Tests: this executor runs the gated delta rule with a per-channel decay (KDA) on the host loop it ran before
        /// its Metal kernels (<see cref="TensorGraphExecutor"/>'s ggml-cpu loop), so a test or a benchmark can hold the kernels to
        /// it in one process (an instance switch: the runs execute on the MLX worker thread, where no async-local flows).</summary>
        internal bool KdaOnHostForTests { get; set; }

        /// <summary>
        /// ggml's gated delta rule on MLX's Metal kernels. A scalar decay: the T=1 decode kernel, the blocked prompt kernel, or
        /// the per-row kernel that keeps every row's state for a verify window (they take the decay factor exp(g) and no output
        /// scale, so q carries ggml's 1/sqrt(S)). A per-channel decay (KDA, g [S, H, T, B]): TensorSharp's KDA kernels
        /// (<see cref="MlxNative.GatedDeltaKda"/>), which take ggml's operands as they are. Other shapes: the host loop.
        /// </summary>
        protected override Tensor GatedDeltaNet(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor state, int snapshots)
        {
            long[] nq = Ne(q), nv = Ne(v), ng = Ne(g);
            int sv = (int)nv[0], h = (int)nv[1], nt = (int)nv[2], ns = (int)nv[3], hk = (int)nq[1];
            int slots = Math.Max(1, snapshots);
            if (ng[0] == sv && sv > 1) return KdaGatedDeltaNet(q, k, v, g, beta, state, snapshots);
            if (ng[0] != 1 || nq[0] != sv || sv % 32 != 0 || h % hk != 0 || (slots != 1 && slots != nt)
                || !(q.Storage is MlxStorage))
                return base.GatedDeltaNet(q, k, v, g, beta, state, snapshots);

            // One decode row takes ggml's q and log decay as they are; other shapes the kernels' (q / sqrt(S), exp(g)).
            bool decode = slots == 1 && nt == 1;
            using Tensor qs = decode ? null : Ops.Mul(null, q, 1f / MathF.Sqrt(sv));
            using Tensor decay = decode ? null : Ops.Exp(null, g);
            MlxNative.MlxArray qa = default, ka = default, va = default, ga = default, ba = default, sa = default;
            MlxNative.MlxArray y = default, next = default, rows = default;
            try
            {
                qa = View(qs ?? q); ka = View(k); va = View(v); ga = View(decay ?? g); ba = View(beta); sa = View(state);
                if (decode)
                    (y, next) = MlxNative.GatedDeltaDecode(qa, ka, va, ga, ba, sa, ns, hk, h, sv, sv);
                else if (slots == 1)
                    MlxNative.GatedDelta(qa, ka, va, ga, ba, sa, ns, nt, hk, h, sv, sv, out y, out next);
                else
                    MlxNative.GatedDeltaRows(qa, ka, va, ga, ba, sa, ns, nt, hk, h, sv, sv, out y, out next, out rows);
                return GatedDeltaResult(y, next, rows, ns, nt, h, sv, slots);
            }
            finally
            {
                foreach (var a in new[] { qa, ka, va, ga, ba, sa, y, next, rows })
                    MlxNative.FreeArray(a);
            }
        }

        /// <summary>
        /// The gated delta rule with a per-channel decay (KDA: GLM-5.3 Flash's and Raon-1 nano's recurrent layers) on
        /// <see cref="MlxNative.GatedDeltaKda"/>: a prompt chunk on the blocked kernel, decode rows and a verify window that keeps
        /// every row's state (snapshots = the rows) on the per-row kernel. q and k [S, Hk, T, B], v [S, H, T, B], g [S, H, T, B]
        /// and beta [1, H, T, B] contiguous, as ggml asks; other snapshot counts, geometries or storages take the host loop.
        /// </summary>
        private Tensor KdaGatedDeltaNet(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor state, int snapshots)
        {
            long[] nq = Ne(q), nk = Ne(k), nv = Ne(v), ng = Ne(g), nb = Ne(beta), nst = Ne(state);
            int sv = (int)nv[0], h = (int)nv[1], nt = (int)nv[2], ns = (int)nv[3], hk = (int)nq[1];
            int slots = Math.Max(1, snapshots);
            bool fits = !KdaOnHostForTests
                && nq[0] == sv && sv % 32 == 0 && hk > 0 && h % hk == 0 && nq[2] == nt && nq[3] == ns
                && nk[0] == nq[0] && nk[1] == nq[1] && nk[2] == nt && nk[3] == ns
                && ng[1] == h && ng[2] == nt && ng[3] == ns && nb[0] == 1 && nb[1] == h && nb[2] == nt && nb[3] == ns
                && nst[0] * nst[1] * nst[2] * nst[3] == (long)sv * sv * h * ns
                && (slots == 1 || slots == nt);
            foreach (Tensor t in new[] { q, k, v, g, beta, state })
                fits &= t.Storage is MlxStorage && t.ElementType == DType.Float32;
            if (!fits) return base.GatedDeltaNet(q, k, v, g, beta, state, snapshots);

            bool keepRows = slots > 1;
            MlxNative.MlxArray qa = default, ka = default, va = default, ga = default, ba = default, sa = default;
            MlxNative.MlxArray y = default, next = default, rows = default;
            try
            {
                qa = View(q); ka = View(k); va = View(v); ga = View(g); ba = View(beta); sa = View(state);
                (y, next, rows) = MlxNative.GatedDeltaKda(qa, ka, va, ga, ba, sa, ns, nt, hk, h, sv, sv, keepRows);
                return GatedDeltaResult(y, next, rows, ns, nt, h, sv, slots);
            }
            finally
            {
                foreach (var a in new[] { qa, ka, va, ga, ba, sa, y, next, rows })
                    MlxNative.FreeArray(a);
            }
        }

        /// <summary>ggml's result of the gated delta rule from a kernel's arrays (the caller keeps and frees them): the outputs
        /// <paramref name="y"/> [ns, nt, h, sv], then the state after the last row <paramref name="next"/> (one slot), or with
        /// <paramref name="slots"/> = nt every row's state from <paramref name="rows"/> [nt, ns, h, sv, sv], newest first (ggml's
        /// slot order). Device parts: the views of either half read it without a concat.</summary>
        private Tensor GatedDeltaResult(MlxNative.MlxArray y, MlxNative.MlxArray next, MlxNative.MlxArray rows, int ns, int nt, int h,
            int sv, int slots)
        {
            MlxNative.MlxArray yFlat = default, sFlat = default, picked = default;
            try
            {
                yFlat = MlxNative.Reshape(y, new[] { ns * nt * h * sv });
                int per = ns * h * sv * sv;
                if (slots == 1)
                {
                    sFlat = MlxNative.Reshape(next, new[] { per });
                    var result = new Tensor(Allocator, DType.Float32, (long)ns * nt * h * sv + per);
                    ((MlxStorage)result.Storage).ReplaceDeviceParts(yFlat, sFlat);
                    yFlat = sFlat = default;
                    return result;
                }
                // Every row's state [T, B, Hv, Dv, Dk]: ggml's snapshot slots are newest first, so the result holds each row's
                // state as its own part in that order (slices, no gather).
                picked = MlxNative.Reshape(rows, new[] { nt * per });
                var parts = new MlxNative.MlxArray[1 + nt];
                parts[0] = yFlat;
                for (int t = 0; t < nt; t++)
                    parts[1 + t] = MlxNative.Slice(picked, new[] { (nt - 1 - t) * per }, new[] { (nt - t) * per }, new[] { 1 });
                var rowsResult = new Tensor(Allocator, DType.Float32, (long)ns * nt * h * sv + (long)nt * per);
                ((MlxStorage)rowsResult.Storage).ReplaceDeviceParts(parts);
                yFlat = default;
                return rowsResult;
            }
            finally
            {
                MlxNative.FreeArray(yFlat);
                MlxNative.FreeArray(sFlat);
                MlxNative.FreeArray(picked);
            }
        }

        /// <summary>Each row's sum (the last axis kept) as one MLX reduction: the tensor ops' sum has no MLX kernel and ran on the
        /// host element by element, a GPU round trip each (Inkling 2's router, 48 a token).</summary>
        protected override Tensor SumRows(Tensor x)
        {
            if (!(x.Storage is MlxStorage) || x.ElementType != DType.Float32) return base.SumRows(x);
            MlxNative.MlxArray xa = default, r = default;
            try
            {
                xa = View(x);
                r = MlxNative.SumAxis(xa, x.DimensionCount - 1, keepDims: true);
                long[] sizes = x.Sizes.ToArray();
                sizes[^1] = 1;
                return Wrap(r, sizes);
            }
            finally
            {
                MlxNative.FreeArray(xa);
                MlxNative.FreeArray(r);
            }
        }

        /// <summary>x / max(|x|, eps) a row, in MLX ops (sum, sqrt, maximum, divide) on the device: the tensor ops' sum and pow
        /// have no MLX kernels (Inkling 2's clip, 144 a token).</summary>
        protected override Tensor L2Norm(Tensor x, float eps)
        {
            if (!(x.Storage is MlxStorage) || x.ElementType != DType.Float32) return base.L2Norm(x, eps);
            MlxNative.MlxArray xa = default, sq = default, sum = default, norm = default, floor = default, denom = default, r = default;
            try
            {
                xa = View(x);
                sq = MlxNative.Binary(MlxNative.MlxBinaryOp.Mul, xa, xa);
                sum = MlxNative.SumAxis(sq, x.DimensionCount - 1, keepDims: true);
                norm = MlxNative.Unary(MlxNative.MlxUnaryOp.Sqrt, sum);
                floor = MlxNative.NewScalar(eps);
                denom = MlxNative.Binary(MlxNative.MlxBinaryOp.Maximum, norm, floor);
                r = MlxNative.Binary(MlxNative.MlxBinaryOp.Div, xa, denom);
                return Wrap(r, x.Sizes);
            }
            finally
            {
                foreach (var a in new[] { xa, sq, sum, norm, floor, denom, r }) MlxNative.FreeArray(a);
            }
        }

        protected override Tensor Sqrt(Tensor x)
        {
            if (x.Storage is not MlxStorage || x.ElementType != DType.Float32) return base.Sqrt(x);
            MlxNative.MlxArray source = default, result = default;
            try
            {
                source = View(x);
                result = MlxNative.Unary(MlxNative.MlxUnaryOp.Sqrt, source);
                return Wrap(result, x.Sizes);
            }
            finally
            {
                MlxNative.FreeArray(source);
                MlxNative.FreeArray(result);
            }
        }

        /// <summary>softplus(x) = logaddexp(x, 0): one MLX op.</summary>
        protected override Tensor Softplus(Tensor x)
        {
            if (!(x.Storage is MlxStorage) || x.ElementType != DType.Float32) return base.Softplus(x);
            MlxNative.MlxArray xa = default, zero = default, r = default;
            try
            {
                xa = View(x);
                zero = MlxNative.NewScalar(0f);
                r = MlxNative.LogAddExp(xa, zero);
                return Wrap(r, x.Sizes);
            }
            finally
            {
                foreach (var a in new[] { xa, zero, r }) MlxNative.FreeArray(a);
            }
        }

        /// <summary>ggml_ssm_conv as MLX's depthwise conv1d: x [n_s, channels, width - 1 + n_t] read
        /// channels-last, the kernel [channels, width] as [channels, width, 1], groups = channels; the
        /// output [n_s, n_t, channels] is ggml's layout.</summary>
        protected override Tensor SsmConv(Tensor x, Tensor kernel)
        {
            if (!(x.Storage is MlxStorage && kernel.Storage is MlxStorage) || x.ElementType != DType.Float32 || kernel.ElementType != DType.Float32)
                return base.SsmConv(x, kernel);
            long ns = x.Sizes[0], channels = x.Sizes[1], length = x.Sizes[2], width = kernel.Sizes[1];
            MlxNative.MlxArray input = default, weight = default, r = default;
            try
            {
                input = ((MlxStorage)x.Storage).CreateArrayView(new[] { (int)ns, (int)length, (int)channels },
                    new[] { x.Strides[0], x.Strides[2], x.Strides[1] }, x.StorageOffset);
                weight = ((MlxStorage)kernel.Storage).CreateArrayView(new[] { (int)channels, (int)width, 1 },
                    new[] { kernel.Strides[0], kernel.Strides[1], 1L }, kernel.StorageOffset);
                r = MlxNative.Conv1d(input, weight, 1, 0, 1, (int)channels);
                return Wrap(r, new[] { ns, length - width + 1, channels });
            }
            finally
            {
                foreach (var a in new[] { input, weight, r }) MlxNative.FreeArray(a);
            }
        }

        /// <summary>A tensor of <paramref name="sizes"/> over <paramref name="array"/> (the caller still frees
        /// its handle).</summary>
        private Tensor Wrap(MlxNative.MlxArray array, ReadOnlySpan<long> sizes)
        {
            var t = new Tensor(Allocator, DType.Float32, sizes);
            ((MlxStorage)t.Storage).ReplaceDeviceArray(MlxNative.Reshape(array, ToInts(sizes)));
            return t;
        }

        private static MlxNative.MlxArray View(Tensor t) => ((MlxStorage)t.Storage).CreateArrayView(t);

    }
}
