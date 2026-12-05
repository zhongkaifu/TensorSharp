// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using TensorSharp.Graph;

namespace TensorSharp.Cuda
{
    public sealed partial class CudaGraphExecutor
    {
        internal bool GroupedNvfp4Experts { get; set; } = Environment.GetEnvironmentVariable("TS_CUDA_NVFP4_GROUPED_EXPERTS") != "0";
        internal long GroupedNvfp4ExpertProducts { get; private set; }

        /// <summary>Lower the shared executor's expert-sorted MulMatId product to TMA tiles, as grouped expert GEMMs do:
        /// quantize the gathered activations once and dispatch all suitable experts together. The independent GEMMs' tile
        /// widths and rounding rules are preserved. Short runs keep their normal q8 matvec or split-K FP4 GEMM.</summary>
        protected override Tensor ExpertProducts(IGraphExpertWeights set, Tensor rows, int[] offsets, RunState run)
        {
            var cuda = (CudaAllocator)Allocator;
            if (!GroupedNvfp4Experts || DirectProducts || FloatProducts || CudaGraphCapture.IsCapturing(cuda)
                || set.Format != 40 || !CudaFp4Kernels.TakesWidth(set.Ne0) || set.Ne1 < 16 || set.Ne1 > int.MaxValue
                || set.Ne1 % 16 != 0 || rows.ElementType != DType.Float32 || rows.Storage is not CudaStorage xs
                || xs.DeviceId != cuda.DeviceId || !rows.IsContiguous() || rows.DimensionCount != 2 || rows.Sizes[1] != set.Ne0
                || cuda.Nvfp4MatvecRows >= CudaFp4Kernels.TmaMinRows || !cuda.Nvfp4ActivationRows(rows.Sizes[0])
                || cuda.Fp4Kernels is not { HasGroupedTma: true } fp4)
                return base.ExpertProducts(set, rows, offsets, run);

            int k = (int)set.Ne0, outDim = (int)set.Ne1, count = offsets[^1];
            int groupedExperts = 0, groupedRows = 0;
            for (int expert = 0; expert + 1 < offsets.Length; expert++)
            {
                int size = offsets[expert + 1] - offsets[expert];
                if (size < CudaFp4Kernels.TmaMinRows) continue;
                groupedExperts++;
                groupedRows += size;
            }
            if (groupedExperts < 4 || groupedRows < (count + 1) / 2)
                return base.ExpertProducts(set, rows, offsets, run);

            var planes = new IntPtr[offsets.Length - 1];
            var groupedPlanes = new IntPtr[groupedExperts];
            var tiles128 = new List<int>();
            var tiles256 = new List<int>();
            int grouped = 0;
            for (int expert = 0; expert < planes.Length; expert++)
            {
                int first = offsets[expert], end = offsets[expert + 1], size = end - first;
                if (size == 0) continue;
                IGraphWeight member;
                try { member = set.Expert(expert); }
                catch (NotSupportedException) { return base.ExpertProducts(set, rows, offsets, run); }
                if (member == null || member.Ne0 != k || member.Ne1 != outDim || member.Ne2 != 1
                    || !CudaQuantizedOps.TryGetNvfp4Planes(cuda, member.CacheKey, member.Data, member.Format, member.Ne0,
                        member.Ne1, member.Bytes, mayUpload: false, out planes[expert]))
                    return base.ExpertProducts(set, rows, offsets, run);
                if (size < CudaFp4Kernels.TmaMinRows) continue;
                if (!CudaFp4Kernels.TakesTma(size, outDim, k, planes[expert], IntPtr.Zero, IntPtr.Zero))
                    return base.ExpertProducts(set, rows, offsets, run);
                groupedPlanes[grouped] = planes[expert];
                int tileRows = size >= CudaFp4Kernels.TmaWideMinRows ? 256 : 128;
                List<int> tiles = tileRows == 256 ? tiles256 : tiles128;
                for (int row = first; row < end; row += tileRows)
                {
                    tiles.Add(grouped);
                    tiles.Add(row);
                    tiles.Add(end);
                }
                grouped++;
            }

            ReadNow(rows);
            cuda.Context.MakeCurrent();
            // Use disjoint activation planes for the grouped products. The regular GEMMs for short expert runs
            // use the allocator's existing split-K or matvec workspace and write directly into their output rows.
            var (codeBytes, scaleBytes, rowScaleBytes) = CudaFp4Kernels.ActivationBytes(count, k);
            using var activations = new Tensor(Allocator, DType.UInt8, codeBytes + scaleBytes + rowScaleBytes);
            IntPtr codes = Ptr(activations), scales = codes + (nint)codeBytes, rowScale = scales + (nint)scaleBytes;
            byte[] descriptors = CudaFp4Kernels.EncodeExpertWeights(groupedPlanes, outDim, k);
            using var weights = new Tensor(Allocator, DType.UInt8, descriptors.Length);
            weights.CopyFrom(descriptors);
            ((CudaStorage)weights.Storage).EnsureDeviceCurrent();
            using Tensor work128 = UploadExpertTiles(tiles128);
            using Tensor work256 = UploadExpertTiles(tiles256);

            var output = run.Keep(new Tensor(Allocator, DType.Float32, count, outDim));
            IntPtr x = Ptr(rows), y = Ptr(output), stream = cuda.Stream.Handle;
            xs.EnsureDeviceCurrent();
            fp4.Quantize(x, codes, scales, rowScale, k, count, stream);
            if (work128 != null)
                fp4.GroupedGemmTma(Ptr(weights), Ptr(work128), tiles128.Count / 3, 128, outDim, k, codes, scales, rowScale, count, y, stream);
            if (work256 != null)
                fp4.GroupedGemmTma(Ptr(weights), Ptr(work256), tiles256.Count / 3, 256, outDim, k, codes, scales, rowScale, count, y, stream);
            for (int expert = 0; expert < planes.Length; expert++)
            {
                int first = offsets[expert], size = offsets[expert + 1] - first;
                if (size == 0 || size >= CudaFp4Kernels.TmaMinRows) continue;
                CudaQuantizedOps.RunResidentMatmul(cuda, cuda.Kernels, planes[expert], CudaQuantizedOps.Nvfp4PlanarType,
                    x + (nint)((long)first * k * sizeof(float)), y + (nint)((long)first * outDim * sizeof(float)), k, outDim, size);
            }
            ((CudaStorage)output.Storage).MarkDeviceModified();
            GroupedNvfp4ExpertProducts++;
            return output;
        }

        private Tensor UploadExpertTiles(List<int> tiles)
        {
            if (tiles.Count == 0) return null;
            var tensor = new Tensor(Allocator, DType.Int32, tiles.Count);
            tensor.SetElementsAsInt(tiles.ToArray());
            ((CudaStorage)tensor.Storage).EnsureDeviceCurrent();
            return tensor;
        }
    }
}
