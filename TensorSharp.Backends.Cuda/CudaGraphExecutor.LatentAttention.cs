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
    /// Exact F32 attention over one shared K = V latent head (GLM-5.3 Flash's NoPE MLA: 512 values a key, the value the key
    /// itself), where the program asks for it (<see cref="GraphAttentionPrecision.ExactF32"/> on a cache window): a selection's
    /// decode rows and verify windows. The flash kernels take heads of 128 or 256 values, so such rows took the generic
    /// attention, whose batched product over the one broadcast head has no device kernel (TensorGraphExecutor.Attention's
    /// addmmbatch host fallback), as a selection's prompt rows did under an F16 mask (now widened on the device for the tiled
    /// path).
    /// </summary>
    public sealed partial class CudaGraphExecutor
    {
        /// <summary>Latent-head attentions <see cref="TryLatentAttention"/> served (tests, probes).</summary>
        internal long LatentAttentions { get; private set; }

        /// <summary>-inf a head: the listed kernel's sink logits for an attention without sinks (exp(-inf - m) adds nothing).</summary>
        private readonly Dictionary<int, Tensor> _noSinks = new();

        /// <summary>
        /// A selection's rows of a decode step or a verify window (up to <see cref="WidestVerifyWindow"/>: an explicit mask computed
        /// on the device) over one shared K = V head of an F16 or F32 cache window, <paramref name="d"/> a multiple of 32 above 256
        /// and at most 512, on the listed kernel (ts_graph_sink_attn_listed with -inf sinks: the legacy direct-CUDA GLM engine's
        /// ts_dsv4_attention_f32 arithmetic, all F32, each (head, row) one block over the keys its row keeps, in column order): a
        /// row's values are its own whatever rows run beside it, so a verify window's row is the decode row at its position, and a
        /// recorded decode step replays it with each position's selection (the cells listed on the device). Declined (the other
        /// paths run) for prompt chunks (the tiled half-operand products: on an A40, 64 heads, the listed kernel took 86 ms of
        /// device time for a 2,048-row causal chunk over 2,048 keys against the tiled path's 16, and 174 against 96 ms under a
        /// selection of about 2,051 of 8,192 keys; design §7.7), causal rows (the decode kernels; each verify row as the decode row at
        /// its position), several KV heads, keys of up to 256 values (the flash kernels' heads), a window that does not start at
        /// the cache's first row, or a module without the kernel.
        /// </summary>
        private bool TryLatentAttention(Tensor q, Tensor k, Tensor v, AttentionMask mask, bool trimmed, float scale, CacheWindow kWindow,
            CacheWindow vWindow, out Tensor output)
        {
            output = null;
            CudaGraphKernels kernels = Kernels;
            if (AttentionPrecisionRequested != GraphAttentionPrecision.ExactF32 || kWindow == null || vWindow == null
                || mask.Pattern != MaskPattern.Explicit || trimmed || !mask.HasTensor
                || kWindow.Start != 0 || vWindow.Start != 0 || kernels is not { TakesSinkAttentionListed: true }
                || q.ElementType != DType.Float32 || q.DimensionCount != 3 || q.Strides[2] != 1 || q.Storage is not CudaStorage
                || k.DimensionCount is < 2 or > 3 || v.DimensionCount is < 2 or > 3 || (k.DimensionCount == 3 && k.Sizes[0] != 1)
                || (v.DimensionCount == 3 && v.Sizes[0] != 1))
                return false;
            int heads = (int)q.Sizes[0], nq = (int)q.Sizes[1], d = (int)q.Sizes[2], nkv = (int)k.Sizes[^2];
            if (d % 32 != 0 || d <= 256 || d > 512 || k.Sizes[^1] != d || v.Sizes[^1] != d || v.Sizes[^2] != nkv || nq < 1
                || nq > WidestVerifyWindow || nkv < 1)
                return false;
            using Tensor kc = HeadFirst(kWindow.Cache), vc = HeadFirst(vWindow.Cache);
            if (kc.ElementType != vc.ElementType || kc.ElementType is not (DType.Float16 or DType.Float32) || !kc.IsContiguous() || !vc.IsContiguous()
                || kc.Sizes[^1] != d || vc.Sizes[^1] != d || kc.Sizes[1] < nkv || vc.Sizes[1] < nkv)
                return false;
            bool half = kc.ElementType == DType.Float16;
            // The kernel reads a lane's 16 dims of a 512-wide row in 16-byte loads.
            long align = half ? 8 : 4;
            if (kc.StorageOffset % align != 0 || vc.StorageOffset % align != 0) return false;
            Tensor sinks = NoSinks(heads);
            if (sinks == null) return false;
            using Tensor rows = SelectionRows(mask.Tensor, nq, nkv);
            if (rows == null) return false;
            using var cells = new Tensor(Allocator, DType.Int32, (long)nq * nkv);
            using var count = new Tensor(Allocator, DType.Int32, nq);
            var result = new Tensor(Allocator, DType.Float32, nq, heads, d);
            Launch(new[] { rows, q, kc, vc, sinks }, new[] { cells, count, result }, (kn, stream) =>
            {
                kn.LaunchMaskCells(Ptr(rows), Ptr(cells), Ptr(count), nq, nkv, stream);
                kn.LaunchSinkAttentionListed(Ptr(q), Ptr(kc), Ptr(vc), Ptr(rows), Ptr(cells), Ptr(count), Ptr(sinks), Ptr(result), nq, heads, d,
                    nkv, q.Strides[1], q.Strides[0], d, d, scale, half, stream);
            });
            LatentAttentions++;
            output = result;
            return true;
        }

        /// <summary>A selection's mask as F32 rows [nq, nkv] on this device (an F16 mask widened on the device), or null.</summary>
        private Tensor SelectionRows(Tensor m, int nq, int nkv)
        {
            if (m == null || m.Storage is not CudaStorage s || s.DeviceId != ((CudaAllocator)Allocator).DeviceId
                || m.ElementCount() != (long)nq * nkv || m.ElementType is not (DType.Float32 or DType.Float16))
                return null;
            if (m.ElementType == DType.Float32) return Contiguous2(m, nq, nkv);
            var rows = new Tensor(Allocator, DType.Float32, nq, nkv);
            using (Tensor halfRows = m.IsContiguous() ? m.CopyRef() : Ops.NewContiguous(m))
            using (Tensor flat = halfRows.View(nq, nkv))
                CopyInto(rows, flat);
            return rows;
        }

        /// <summary>-inf for <paramref name="heads"/> heads, made outside a recording and kept (null while recording before one
        /// was made: the step then takes the other paths).</summary>
        private Tensor NoSinks(int heads)
        {
            lock (_noSinks)
            {
                if (_noSinks.TryGetValue(heads, out Tensor kept)) return kept;
                if (CudaGraphCapture.IsCapturing((CudaAllocator)Allocator)) return null;
                var sinks = new Tensor(Allocator, DType.Float32, heads);
                Ops.Fill(sinks, float.NegativeInfinity);
                _noSinks[heads] = sinks;
                return sinks;
            }
        }
    }
}
