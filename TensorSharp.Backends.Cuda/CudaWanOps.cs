// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Tensor-level wrappers for the Wan video direct-backend kernels
// (ts_wan_* in tensorsharp_kernels.cu). Every method returns false when the
// tensors are not device-resident contiguous F32 or the kernel is missing from
// the loaded PTX (built before these kernels existed) — callers fall back to
// their generic path.
using System;
using TensorSharp.Cuda;
using TensorSharp.Cuda.Interop;

namespace TensorSharp.Cuda
{
    public static class CudaWanOps
    {
        /// <summary>Streaming multi-head attention over token-major [seq, heads, headDim]
        /// q/k/v with independent kv length and optional additive [heads, sq, sk] bias.</summary>
        public static bool TryAttention(Tensor result, Tensor query, Tensor key, Tensor value, Tensor bias,
            int numHeads, int seqQ, int seqK, int headDim, float scale)
        {
            long expQ = (long)seqQ * numHeads * headDim;
            long expK = (long)seqK * numHeads * headDim;
            if (!CudaKernelOps.TryGetContiguousFloat(result, out CudaStorage resultStorage, out IntPtr resultPtr, out int resultCount) ||
                !CudaKernelOps.TryGetContiguousFloat(query, out CudaStorage queryStorage, out IntPtr queryPtr, out int queryCount) ||
                !CudaKernelOps.TryGetContiguousFloat(key, out CudaStorage keyStorage, out IntPtr keyPtr, out int keyCount) ||
                !CudaKernelOps.TryGetContiguousFloat(value, out CudaStorage valueStorage, out IntPtr valuePtr, out int valueCount) ||
                seqQ <= 0 || seqK <= 0 || numHeads <= 0 || headDim <= 0 ||
                resultCount != expQ || queryCount != expQ || keyCount != expK || valueCount != expK)
            {
                return false;
            }

            IntPtr biasPtr = IntPtr.Zero;
            CudaStorage biasStorage = null;
            if (bias != null)
            {
                if (!CudaKernelOps.TryGetContiguousFloat(bias, out biasStorage, out biasPtr, out int biasCount) ||
                    biasCount != (long)numHeads * seqQ * seqK)
                    return false;
            }

            CudaAllocator allocator = resultStorage.AllocatorImpl;
            if (!CudaKernelOps.TryGetKernels(allocator, out CudaKernels kernels) || !kernels.HasWanAttentionF32(headDim))
                return false;

            queryStorage.EnsureDeviceCurrent();
            keyStorage.EnsureDeviceCurrent();
            valueStorage.EnsureDeviceCurrent();
            biasStorage?.EnsureDeviceCurrent();
            allocator.Context.MakeCurrent();
            kernels.LaunchWanAttentionF32(queryPtr, keyPtr, valuePtr, biasPtr, resultPtr,
                numHeads, seqQ, seqK, headDim, scale, allocator.Stream.Handle);
            resultStorage.MarkDeviceModified();
            return true;
        }

        /// <summary>
        /// Multi-head attention over token-major q [sq, heads * headDim] and k, v [sk, heads * headDim] (an additive bias
        /// [heads, sq, sk] optional: T5's relative positions, added after the scale), as the direct Wan engines route it: past
        /// 100 GFLOP an unbiased attention takes the chunked per-head GEMMs on IEEE-half operands (<see cref="ChunkedAttention"/>,
        /// about 3.6x the streaming kernel's rate on a 14K-token self-attention); below, the streaming F32 kernel
        /// (<see cref="TryAttention"/>), else the vision kernel for a square unbiased one, else the chunked GEMMs in F32.
        /// </summary>
        public static void Attention(Tensor result, Tensor q, Tensor k, Tensor v, Tensor bias, int heads, int sq, int sk, int headDim,
            float scale)
        {
            long attnFlop = 4L * sq * sk * heads * headDim;
            bool preferGemm = bias == null && attnFlop > 100_000_000_000L;
            if (!preferGemm && TryAttention(result, q, k, v, bias, heads, sq, sk, headDim, scale)) return;
            if (!preferGemm && bias == null && sq == sk && CudaFusedOps.TryVisionAttention(result, q, k, v, heads, sq, headDim, scale)) return;
            ChunkedAttention(result, q, k, v, bias, heads, sq, sk, headDim, scale, halfOperands: preferGemm);
        }

        /// <summary>
        /// The chunked per-head GEMM + softmax attention of the direct Wan engines on CUDA: per head, q's rows in chunks of at most
        /// 64M scores, scale q k^T (+ bias), the row softmax, then the product with v written into the head's columns of
        /// <paramref name="result"/>. <paramref name="halfOperands"/> runs both GEMMs on IEEE-half operands (the scores' rounded
        /// here, <see cref="TryHalfScores"/>; the output's by <see cref="CudaHalfOperandGemm"/>), the long-sequence route chosen
        /// for speed; scores, softmax and output stay F32.
        /// </summary>
        public static void ChunkedAttention(Tensor result, Tensor q, Tensor k, Tensor v, Tensor bias, int heads, int sq, int sk,
            int headDim, float scale, bool halfOperands)
        {
            const long budget = 64L << 20;   // score elements per chunk
            int qChunk = (int)Math.Max(1, Math.Min(sq, budget / Math.Max(1, sk)));
            for (int h = 0; h < heads; h++)
            {
                using var kNv = k.Narrow(1, (long)h * headDim, headDim);
                using var kh = Ops.NewContiguous(kNv);                 // [sk, hd]
                using var khT = kh.Transpose();                        // [hd, sk]
                using var vNv = v.Narrow(1, (long)h * headDim, headDim);
                using var vh = Ops.NewContiguous(vNv);                 // [sk, hd]
                for (int q0 = 0; q0 < sq; q0 += qChunk)
                {
                    int qn = Math.Min(qChunk, sq - q0);
                    using var qRows = q.Narrow(0, q0, qn);
                    using var qNv = qRows.Narrow(1, (long)h * headDim, headDim);
                    using var qh = Ops.NewContiguous(qNv);             // [qn, hd]
                    using var scores = new Tensor(result.Allocator, DType.Float32, qn, sk);
                    if (!halfOperands || !(TryHalfScores(scores, qh, kh, scale) || CudaHalfOperandGemm.TryAddmm(scores, 0f, scores, scale, qh, khT)))
                        Ops.Addmm(scores, 0f, scores, scale, qh, khT);
                    if (bias != null)
                    {
                        using var bSel = bias.Select(0, h);            // [sq, sk]
                        using var bh = bSel.Narrow(0, q0, qn);
                        Ops.Add(scores, scores, bh);
                    }
                    Ops.Softmax(scores, scores);
                    using var oh = new Tensor(result.Allocator, DType.Float32, qn, headDim);
                    if (!halfOperands || !CudaHalfOperandGemm.TryAddmm(oh, 0f, oh, 1f, scores, vh))
                        Ops.Addmm(oh, 0f, oh, 1f, scores, vh);
                    using var oRows = result.Narrow(0, q0, qn);
                    using var dst = oRows.Narrow(1, (long)h * headDim, headDim);
                    Ops.Copy(dst, oh);
                }
            }
        }

        /// <summary>
        /// scores [qn, sk] = scale * q [qn, hd] k [sk, hd]^T on IEEE-half operands with F32 accumulation: q and k rounded to half
        /// (round to nearest) here, then cuBLAS's F16 GEMM (<c>CUBLAS_COMPUTE_32F</c>). <c>CUBLAS_COMPUTE_32F_FAST_16F</c> on the
        /// F32 operands only permits half operands: cuBLAS 13.2 on an RTX 4090 (sm_89) ran this 128-deep product as its SIMT
        /// SGEMM (ampere_sgemm_128x64_tn, exact F32 operands, 1.8x the tensor-op product's time) where an A40 (sm_86) took its
        /// FP16 tensor-op kernel, so the long-sequence route was not the half-operand attention it is everywhere else
        /// (CudaF32GemmPrecisionTests.DirectAttention_TakesHalfOperandsOnlyOnTheLongSequenceRoute). False, having done nothing,
        /// for tensors that are not contiguous F32 on CUDA.
        /// </summary>
        private static bool TryHalfScores(Tensor scores, Tensor q, Tensor k, float scale)
        {
            if (!CudaKernelOps.TryGetContiguousFloat(scores, out CudaStorage scoresStorage, out IntPtr scoresPtr, out _) ||
                !CudaKernelOps.TryGetContiguousFloat(q, out CudaStorage qStorage, out IntPtr qPtr, out int qCount) ||
                !CudaKernelOps.TryGetContiguousFloat(k, out CudaStorage kStorage, out IntPtr kPtr, out int kCount) ||
                q.DimensionCount != 2 || k.DimensionCount != 2 || scores.DimensionCount != 2 || q.Sizes[1] != k.Sizes[1] ||
                scores.Sizes[0] != q.Sizes[0] || scores.Sizes[1] != k.Sizes[0])
            {
                return false;
            }
            CudaAllocator allocator = scoresStorage.AllocatorImpl;
            if (!CudaKernelOps.TryGetKernels(allocator, out CudaKernels kernels))
                return false;
            int qn = checked((int)q.Sizes[0]), sk = checked((int)k.Sizes[0]), hd = checked((int)q.Sizes[1]);
            using var q16 = new Tensor(scores.Allocator, DType.Float16, qn, hd);
            using var k16 = new Tensor(scores.Allocator, DType.Float16, sk, hd);
            if (!CudaKernelOps.TryGetContiguousFloatOrHalf(q16, out CudaStorage q16Storage, out IntPtr q16Ptr, out _, out _) ||
                !CudaKernelOps.TryGetContiguousFloatOrHalf(k16, out CudaStorage k16Storage, out IntPtr k16Ptr, out _, out _))
                return false;
            qStorage.EnsureDeviceCurrent();
            kStorage.EnsureDeviceCurrent();
            allocator.Context.MakeCurrent();
            IntPtr stream = allocator.Stream.Handle;
            kernels.LaunchConvertF32F16(qPtr, q16Ptr, qCount, stream);
            kernels.LaunchConvertF32F16(kPtr, k16Ptr, kCount, stream);
            q16Storage.MarkDeviceModified();
            k16Storage.MarkDeviceModified();
            // scores (row-major [qn, sk]) as column-major [sk, qn] = k16^T (k16 row-major [sk, hd]) x q16 (row-major [qn, hd]).
            allocator.Blas.SetStream(stream);
            float alpha = scale, beta = 0f;
            CublasApi.cublasGemmEx(
                allocator.Blas.Handle,
                CublasApi.CUBLAS_OP_T, CublasApi.CUBLAS_OP_N,
                sk, qn, hd,
                ref alpha,
                k16Ptr, CublasApi.CUDA_R_16F, hd,
                q16Ptr, CublasApi.CUDA_R_16F, hd,
                ref beta,
                scoresPtr, CublasApi.CUDA_R_32F, sk,
                CublasApi.CUBLAS_COMPUTE_32F, CublasApi.CUBLAS_GEMM_DEFAULT).ThrowOnCublasError();
            scoresStorage.MarkDeviceModified();
            return true;
        }

        /// <summary>In-place interleaved-pair RoPE over x [seq, heads*headDim] with
        /// pair-duplicated [seq, headDim] cos/sin tables.</summary>
        public static bool TryRopeInterleaved(Tensor x, Tensor cos, Tensor sin, int heads, int seq, int headDim)
        {
            if (!CudaKernelOps.TryGetContiguousFloat(x, out CudaStorage xStorage, out IntPtr xPtr, out int xCount) ||
                !CudaKernelOps.TryGetContiguousFloat(cos, out CudaStorage cosStorage, out IntPtr cosPtr, out int cosCount) ||
                !CudaKernelOps.TryGetContiguousFloat(sin, out CudaStorage sinStorage, out IntPtr sinPtr, out int sinCount) ||
                xCount != (long)seq * heads * headDim ||
                cosCount != (long)seq * headDim || sinCount != (long)seq * headDim)
            {
                return false;
            }
            CudaAllocator allocator = xStorage.AllocatorImpl;
            if (!CudaKernelOps.TryGetKernels(allocator, out CudaKernels kernels) || !kernels.HasWanRopeF32)
                return false;
            xStorage.EnsureDeviceCurrent();
            cosStorage.EnsureDeviceCurrent();
            sinStorage.EnsureDeviceCurrent();
            allocator.Context.MakeCurrent();
            kernels.LaunchWanRopeF32(xPtr, cosPtr, sinPtr, heads, seq, headDim, allocator.Stream.Handle);
            xStorage.MarkDeviceModified();
            return true;
        }

        /// <summary>y[r, c] = x[r, c] * (1 + scale[c]) + shift[c] over rows [rowFrom, rowFrom+rowCount).
        /// y and x may be the same tensor.</summary>
        public static bool TryModulateRows(Tensor y, Tensor x, Tensor shift, Tensor scale, long rowFrom, long rowCount)
        {
            if (!CudaKernelOps.TryGetContiguousFloat(y, out CudaStorage yStorage, out IntPtr yPtr, out int yCount) ||
                !CudaKernelOps.TryGetContiguousFloat(x, out CudaStorage xStorage, out IntPtr xPtr, out int xCount) ||
                !CudaKernelOps.TryGetContiguousFloat(shift, out CudaStorage shiftStorage, out IntPtr shiftPtr, out int shiftCount) ||
                !CudaKernelOps.TryGetContiguousFloat(scale, out CudaStorage scaleStorage, out IntPtr scalePtr, out int scaleCount) ||
                x.DimensionCount != 2 || yCount != xCount)
            {
                return false;
            }
            int cols = checked((int)x.Sizes[1]);
            if (shiftCount < cols || scaleCount < cols || rowFrom < 0 || rowFrom + rowCount > x.Sizes[0])
                return false;
            CudaAllocator allocator = yStorage.AllocatorImpl;
            if (!CudaKernelOps.TryGetKernels(allocator, out CudaKernels kernels) || !kernels.HasWanModulateF32)
                return false;
            xStorage.EnsureDeviceCurrent();
            shiftStorage.EnsureDeviceCurrent();
            scaleStorage.EnsureDeviceCurrent();
            if (!ReferenceEquals(yStorage, xStorage)) yStorage.EnsureDeviceCurrent();
            allocator.Context.MakeCurrent();
            kernels.LaunchWanModulateF32(yPtr, xPtr, shiftPtr, scalePtr, rowFrom, rowCount, cols, allocator.Stream.Handle);
            yStorage.MarkDeviceModified();
            return true;
        }

        /// <summary>x[r, c] += v[r, c] * gate[c] over rows [rowFrom, rowFrom+rowCount).</summary>
        public static bool TryGateAddRows(Tensor x, Tensor v, Tensor gate, long rowFrom, long rowCount)
        {
            if (!CudaKernelOps.TryGetContiguousFloat(x, out CudaStorage xStorage, out IntPtr xPtr, out int xCount) ||
                !CudaKernelOps.TryGetContiguousFloat(v, out CudaStorage vStorage, out IntPtr vPtr, out int vCount) ||
                !CudaKernelOps.TryGetContiguousFloat(gate, out CudaStorage gateStorage, out IntPtr gatePtr, out int gateCount) ||
                x.DimensionCount != 2 || vCount != xCount)
            {
                return false;
            }
            int cols = checked((int)x.Sizes[1]);
            if (gateCount < cols || rowFrom < 0 || rowFrom + rowCount > x.Sizes[0])
                return false;
            CudaAllocator allocator = xStorage.AllocatorImpl;
            if (!CudaKernelOps.TryGetKernels(allocator, out CudaKernels kernels) || !kernels.HasWanGateAddF32)
                return false;
            xStorage.EnsureDeviceCurrent();
            vStorage.EnsureDeviceCurrent();
            gateStorage.EnsureDeviceCurrent();
            allocator.Context.MakeCurrent();
            kernels.LaunchWanGateAddF32(xPtr, vPtr, gatePtr, rowFrom, rowCount, cols, allocator.Stream.Handle);
            xStorage.MarkDeviceModified();
            return true;
        }

        /// <summary>In-place x[r, c] *= gain[c].</summary>
        public static bool TryScaleCols(Tensor x, Tensor gain)
        {
            if (!CudaKernelOps.TryGetContiguousFloat(x, out CudaStorage xStorage, out IntPtr xPtr, out int xCount) ||
                !CudaKernelOps.TryGetContiguousFloat(gain, out CudaStorage gainStorage, out IntPtr gainPtr, out int gainCount) ||
                x.DimensionCount != 2)
            {
                return false;
            }
            int cols = checked((int)x.Sizes[1]);
            if (gainCount < cols)
                return false;
            CudaAllocator allocator = xStorage.AllocatorImpl;
            if (!CudaKernelOps.TryGetKernels(allocator, out CudaKernels kernels) || !kernels.HasWanScaleColsF32)
                return false;
            xStorage.EnsureDeviceCurrent();
            gainStorage.EnsureDeviceCurrent();
            allocator.Context.MakeCurrent();
            kernels.LaunchWanScaleColsF32(xPtr, gainPtr, x.Sizes[0], cols, allocator.Stream.Handle);
            xStorage.MarkDeviceModified();
            return true;
        }

        /// <summary>im2col over a [C, H, W] frame into columns [C*KH*KW, bandOh*OW] for
        /// the output row band [oy0, oy0+bandOh).</summary>
        public static bool TryIm2Col(Tensor col, Tensor input, int c, int h, int w, int kh, int kw,
            int oh, int ow, int padH, int padW, int strideH, int strideW, int oy0, int bandOh)
        {
            if (!CudaKernelOps.TryGetContiguousFloat(col, out CudaStorage colStorage, out IntPtr colPtr, out int colCount) ||
                !CudaKernelOps.TryGetContiguousFloat(input, out CudaStorage inputStorage, out IntPtr inputPtr, out int inputCount) ||
                colCount != (long)c * kh * kw * bandOh * ow || inputCount < (long)c * h * w)
            {
                return false;
            }
            CudaAllocator allocator = colStorage.AllocatorImpl;
            if (!CudaKernelOps.TryGetKernels(allocator, out CudaKernels kernels) || !kernels.HasWanIm2colF32)
                return false;
            inputStorage.EnsureDeviceCurrent();
            allocator.Context.MakeCurrent();
            kernels.LaunchWanIm2colF32(inputPtr, colPtr, c, h, w, kh, kw, oh, ow,
                padH, padW, strideH, strideW, oy0, bandOh, allocator.Stream.Handle);
            colStorage.MarkDeviceModified();
            return true;
        }

        /// <summary>In-place channel RMS norm over a [C, HW] frame with per-channel gain.</summary>
        public static bool TryChannelRms(Tensor x, Tensor gamma, int c, long hw, float eps)
        {
            if (!CudaKernelOps.TryGetContiguousFloat(x, out CudaStorage xStorage, out IntPtr xPtr, out int xCount) ||
                !CudaKernelOps.TryGetContiguousFloat(gamma, out CudaStorage gammaStorage, out IntPtr gammaPtr, out int gammaCount) ||
                xCount < (long)c * hw || gammaCount < c)
            {
                return false;
            }
            CudaAllocator allocator = xStorage.AllocatorImpl;
            if (!CudaKernelOps.TryGetKernels(allocator, out CudaKernels kernels) || !kernels.HasWanChanRmsF32)
                return false;
            xStorage.EnsureDeviceCurrent();
            gammaStorage.EnsureDeviceCurrent();
            allocator.Context.MakeCurrent();
            kernels.LaunchWanChanRmsF32(xPtr, gammaPtr, c, hw, eps, allocator.Stream.Handle);
            xStorage.MarkDeviceModified();
            return true;
        }

        /// <summary>Device zero-fill of a contiguous F32 tensor (Ops.Fill routes CUDA
        /// storage through the elementwise CPU fallback, which round-trips the buffer).</summary>
        public static bool TryZero(Tensor t)
        {
            if (!CudaKernelOps.TryGetContiguousFloat(t, out CudaStorage storage, out IntPtr ptr, out int count))
                return false;
            CudaAllocator allocator = storage.AllocatorImpl;
            storage.EnsureDeviceCurrent();
            allocator.Context.MakeCurrent();
            Interop.CudaDriverApi.cuMemsetD8Async(ptr, 0, (UIntPtr)((long)count * sizeof(float)), allocator.Stream.Handle);
            storage.MarkDeviceModified();
            return true;
        }

        /// <summary>Nearest x2 spatial upsample [C, H, W] -> [C, 2H, 2W].</summary>
        public static bool TryUpsample2x(Tensor dst, Tensor src, int c, int h, int w)
        {
            if (!CudaKernelOps.TryGetContiguousFloat(dst, out CudaStorage dstStorage, out IntPtr dstPtr, out int dstCount) ||
                !CudaKernelOps.TryGetContiguousFloat(src, out CudaStorage srcStorage, out IntPtr srcPtr, out int srcCount) ||
                dstCount != (long)c * 4 * h * w || srcCount < (long)c * h * w)
            {
                return false;
            }
            CudaAllocator allocator = dstStorage.AllocatorImpl;
            if (!CudaKernelOps.TryGetKernels(allocator, out CudaKernels kernels) || !kernels.HasWanUpsample2xF32)
                return false;
            srcStorage.EnsureDeviceCurrent();
            allocator.Context.MakeCurrent();
            kernels.LaunchWanUpsample2xF32(srcPtr, dstPtr, c, h, w, allocator.Stream.Handle);
            dstStorage.MarkDeviceModified();
            return true;
        }
    }
}
