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
    /// itself), where the program asks for it (<see cref="GraphAttentionPrecision.ExactF32"/> on a cache window): the decode rows
    /// and verify windows, a selection's or causal. The flash kernels take heads of 128 or 256 values, so a selection's rows took
    /// the generic attention, whose batched product over the one broadcast head has no device kernel (TensorGraphExecutor.Attention's
    /// addmmbatch host fallback), as a selection's prompt rows did under an F16 mask (now widened on the device for the tiled
    /// path), and causal rows the GQA decode kernel (a block a head over the whole window).
    /// </summary>
    public sealed partial class CudaGraphExecutor
    {
        /// <summary>Latent-head attentions <see cref="TryLatentAttention"/> served (tests, probes).</summary>
        internal long LatentAttentions { get; private set; }

        /// <summary>Tests: the listed sink attention reads every listed key's mask value (<see cref="CudaGraphKernels.LaunchMaskCells"/>)
        /// even where the kept values are zeros (<see cref="CudaGraphKernels.LaunchMaskCellsZero"/>).</summary>
        internal bool ListedMaskReadsForTests { get; set; }

        /// <summary>-inf a head: the listed kernel's sink logits for an attention without sinks (exp(-inf - m) adds nothing).</summary>
        private readonly Dictionary<int, Tensor> _noSinks = new();

        /// <summary>
        /// A selection's rows of a decode step or a verify window (up to <see cref="WidestVerifyWindow"/>: an explicit mask computed
        /// on the device) over one shared K = V head of an F16 or F32 cache window, its width a multiple of 32 above 256 and at
        /// most 512, on the listed kernel (ts_graph_sink_attn_listed with -inf sinks: the deleted direct-CUDA GLM engine's
        /// ts_dsv4_attention_f32 arithmetic, all F32, each (head, row) one block over the keys its row keeps, in column order): a
        /// row's values are its own whatever rows run beside it, so a verify window's row is the decode row at its position, and a
        /// recorded decode step replays it with each position's selection (the cells listed on the device). Declined (the other
        /// paths run) for prompt chunks (the tiled half-operand products: on an A40, 64 heads, the listed kernel took 86 ms of
        /// device time for a 2,048-row causal chunk over 2,048 keys against the tiled path's 16, and 174 against 96 ms under a
        /// selection of about 2,051 of 8,192 keys; design §7.7), causal rows (<see cref="TryLatentCausalRows"/>), several KV heads, keys of up to 256 values (the flash kernels' heads), a window that does not start at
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
                // A selection's kept cells are zeros of the mask (a causal mask's): the kernel then reads none of them.
                if (kn.TakesMaskCellsZero && !ListedMaskReadsForTests) kn.LaunchMaskCellsZero(Ptr(rows), Ptr(cells), Ptr(count), nq, nkv, stream);
                else kn.LaunchMaskCells(Ptr(rows), Ptr(cells), Ptr(count), nq, nkv, stream);
                kn.LaunchSinkAttentionListed(Ptr(q), Ptr(kc), Ptr(vc), Ptr(rows), Ptr(cells), Ptr(count), Ptr(sinks), Ptr(result), nq, heads, d,
                    nkv, q.Strides[1], q.Strides[0], d, d, scale, half, stream);
            });
            LatentAttentions++;
            output = result;
            return true;
        }

        /// <summary>
        /// Causal rows of a decode step or a verify window (up to <see cref="WidestVerifyWindow"/>) over the same one shared K = V
        /// latent head, before the step selects (GLM-5.3 Flash's MLA within its budget of cells), on the listed kernel too: each row
        /// lists the window's first cells (<see cref="LatentCells"/>, 0, 1, 2, ...) up to its length, with no mask (zeros) and -inf
        /// sinks, the legacy direct-CUDA engine's arithmetic for every decode row (its ts_dsv4_attention_f32), so a verify row is
        /// the decode row at its position and a row crossing into the selection keeps its kernel. A row's length is read on the
        /// device when the step is recorded (<see cref="CudaDecodeDynParams"/>: a decode row's attended keys, a verify window's
        /// rows each their own block; a recorded window of more rows than those blocks aborts the recording), else uploaded with
        /// the launch. The GQA decode kernel took a block a head over the whole window, every head reading the one latent head
        /// again (UD-Q3_K_XL on four A40s: 3.26 ms of each decode step's device time against the legacy's 0.79, nsys, design
        /// §7.7). Declined (the other paths run) where <see cref="TryLatentAttention"/>'s operands do not hold, for prompt chunks,
        /// a sliding floor, or a module without the kernel.
        /// </summary>
        private bool TryLatentCausalRows(Tensor q, Tensor k, Tensor v, AttentionMask mask, bool trimmed, float scale, CacheWindow kWindow,
            CacheWindow vWindow, bool promptChunk, out Tensor output)
        {
            output = null;
            CudaGraphKernels kernels = Kernels;
            MaskPattern pattern = trimmed ? mask.Trimmed : mask.Pattern;
            int floor = trimmed ? mask.TrimmedFloor : mask.Floor;
            if (AttentionPrecisionRequested != GraphAttentionPrecision.ExactF32 || kWindow == null || vWindow == null || promptChunk
                || pattern is not (MaskPattern.Causal or MaskPattern.None) || floor != 0
                || kWindow.Start != 0 || vWindow.Start != 0 || kernels is not { TakesSinkAttentionListed: true }
                || q.ElementType != DType.Float32 || q.DimensionCount != 3 || q.Strides[2] != 1 || q.Storage is not CudaStorage
                || k.DimensionCount is < 2 or > 3 || v.DimensionCount is < 2 or > 3 || (k.DimensionCount == 3 && k.Sizes[0] != 1)
                || (v.DimensionCount == 3 && v.Sizes[0] != 1))
                return false;
            int heads = (int)q.Sizes[0], nq = (int)q.Sizes[1], d = (int)q.Sizes[2];
            int keys = trimmed ? mask.Keys : (int)k.Sizes[^2];
            if (d % 32 != 0 || d <= 256 || d > 512 || k.Sizes[^1] != d || v.Sizes[^1] != d || nq < 1 || nq > WidestVerifyWindow
                || keys - (nq - 1) < 1 || (pattern == MaskPattern.None && nq > 1))
                return false;
            using Tensor kc = HeadFirst(kWindow.Cache), vc = HeadFirst(vWindow.Cache);
            if (kc.ElementType != vc.ElementType || kc.ElementType is not (DType.Float16 or DType.Float32) || !kc.IsContiguous() || !vc.IsContiguous()
                || kc.Sizes[^1] != d || vc.Sizes[^1] != d || kc.Sizes[1] < keys || vc.Sizes[1] < keys)
                return false;
            bool half = kc.ElementType == DType.Float16;
            long align = half ? 8 : 4;
            if (kc.StorageOffset % align != 0 || vc.StorageOffset % align != 0) return false;
            var cuda = (CudaAllocator)Allocator;
            bool capturing = CudaGraphCapture.IsCapturing(cuda);
            // Kept rows made outside a recording; a recording that finds them missing or short runs unrecorded (it makes them). A
            // causal row's keys are cells 0 .. n - 1 with a mask of 0: the kernel reads neither a cell list nor a mask for them
            // (null), the same scores and softmax as over the listed iota and zeros, without two dependent loads a key.
            Tensor sinks = NoSinks(heads);
            if (sinks == null)
                throw new CudaGraphCaptureAbortedException("the latent attention's kept rows are made outside a recording");
            IntPtr dyn = CudaDecodeDynParams.GetActiveDevicePtr(cuda, kc.Storage);
            bool onDevice = dyn != IntPtr.Zero && nq <= CudaDecodeDynParams.WindowRowBlocks;
            if (capturing && !onDevice)
                throw new CudaGraphCaptureAbortedException("a latent attention's rows whose lengths a recording cannot read on the device");
            var result = new Tensor(Allocator, DType.Float32, nq, heads, d);
            long qRow = q.Strides[1], qHead = q.Strides[0];
            if (onDevice)
            {
                // Recorded (or run with the step's lengths on the device): each row reads its own attended keys.
                Launch(new[] { q, kc, vc, sinks }, new[] { result }, (kn, stream) =>
                {
                    for (int r = 0; r < nq; r++)
                    {
                        IntPtr count = dyn;
                        if (nq > 1)
                        {
                            CudaDecodeDynParams.WindowRow(nq - 1 - r);
                            try { count = CudaDecodeDynParams.GetActiveDevicePtr(cuda, kc.Storage); }
                            finally { CudaDecodeDynParams.WindowRow(null); }
                        }
                        kn.LaunchSinkAttentionListed(Ptr(q) + (nint)(r * qRow * sizeof(float)), Ptr(kc), Ptr(vc), IntPtr.Zero, IntPtr.Zero, count, Ptr(sinks),
                            Ptr(result) + (nint)((long)r * heads * d * sizeof(float)), 1, heads, d, 0, qRow, qHead, d, d, scale, half, stream);
                    }
                });
            }
            else
            {
                var lengths = new int[nq];
                for (int r = 0; r < nq; r++) lengths[r] = keys - (nq - 1 - r);
                using var count = new Tensor(Allocator, DType.Int32, nq);
                count.Storage.SetElementsAsInt(0, lengths);
                // nkv 0: every row reads the same cells and zeros from their start.
                Launch(new[] { q, kc, vc, sinks, count }, new[] { result }, (kn, stream) =>
                    kn.LaunchSinkAttentionListed(Ptr(q), Ptr(kc), Ptr(vc), IntPtr.Zero, IntPtr.Zero, Ptr(count), Ptr(sinks), Ptr(result), nq, heads,
                        d, 0, qRow, qHead, d, d, scale, half, stream));
            }
            LatentAttentions++;
            output = result;
            return true;
        }

        /// <summary>The cells 0 .. n - 1 (Int32) and n zeros (F32) of at least <paramref name="n"/> cells, made outside a recording
        /// and kept, grown in powers of two (nulls while recording before ones that wide were made). A grown pair does not free the
        /// one it replaces: a recorded decode step of a smaller slot holds its pointers and replays after the growth (freed, they
        /// were an illegal address in a real-weight serving run: a short slot's recording replayed after a 2K prompt's slot grew
        /// them); the executor frees them all on its disposal.</summary>
        internal (Tensor Cells, Tensor Zeros) LatentCells(int n)
        {
            lock (_noSinks)
            {
                if (_latentCells != null && _latentCells.Sizes[0] >= n) return (_latentCells, _latentZeros);
                if (CudaGraphCapture.IsCapturing((CudaAllocator)Allocator)) return (null, null);
                int wide = 4096;
                while (wide < n) wide *= 2;
                var iota = new int[wide];
                for (int i = 0; i < wide; i++) iota[i] = i;
                var cells = new Tensor(Allocator, DType.Int32, wide);
                cells.Storage.SetElementsAsInt(0, iota);
                var zeros = new Tensor(Allocator, DType.Float32, wide);
                Ops.Fill(zeros, 0f);
                if (_latentCells != null) _retiredLatentCells.Add((_latentCells, _latentZeros));
                (_latentCells, _latentZeros) = (cells, zeros);
                return (cells, zeros);
            }
        }

        private Tensor _latentCells, _latentZeros;
        private readonly List<(Tensor Cells, Tensor Zeros)> _retiredLatentCells = new();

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
