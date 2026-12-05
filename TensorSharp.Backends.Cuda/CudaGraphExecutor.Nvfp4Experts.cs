// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp.Cuda.Interop;
using TensorSharp.Graph;

namespace TensorSharp.Cuda
{
    public sealed partial class CudaGraphExecutor
    {
        internal bool GroupedNvfp4Experts { get; set; } = Environment.GetEnvironmentVariable("TS_CUDA_NVFP4_GROUPED_EXPERTS") != "0";
        internal bool ReuseGroupedNvfp4Input { get; set; } = Environment.GetEnvironmentVariable("TS_CUDA_NVFP4_GROUPED_REUSE_INPUT") != "0";
        internal bool GroupedNvfp4ShortGemm { get; set; } = Environment.GetEnvironmentVariable("TS_CUDA_NVFP4_GROUPED_SHORT") != "0";
        internal long GroupedNvfp4ExpertProducts { get; private set; }
        internal long GroupedNvfp4InputReuses { get; private set; }
        internal long GroupedNvfp4ShortBatches { get; private set; }

        private (Tensor Source, Tensor Planes) _groupedNvfp4Input;

        private void ReleaseGroupedNvfp4Input()
        {
            _groupedNvfp4Input.Planes?.Dispose();
            _groupedNvfp4Input = default;
        }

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
            // Gate and up can read the same gathered rows from the shared route plan. These private rows are never
            // a graph op's output, so their tensor identity identifies their data until the run ends.
            bool cacheInput = ReuseGroupedNvfp4Input && cuda.Stream == cuda.MainStream;
            Tensor planesInput = cacheInput && ReferenceEquals(_groupedNvfp4Input.Source, rows) ? _groupedNvfp4Input.Planes : null;
            if (cacheInput && planesInput == null) ReleaseGroupedNvfp4Input();
            var (codeBytes, scaleBytes, rowScaleBytes) = CudaFp4Kernels.ActivationBytes(count, k);
            using Tensor temporary = cacheInput ? null : new Tensor(Allocator, DType.UInt8, codeBytes + scaleBytes + rowScaleBytes);
            bool quantizeInput = planesInput == null;
            Tensor activations = planesInput ?? temporary ?? new Tensor(Allocator, DType.UInt8, codeBytes + scaleBytes + rowScaleBytes);
            if (cacheInput) _groupedNvfp4Input = (rows, activations);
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
            if (quantizeInput)
            {
                fp4.Quantize(x, codes, scales, rowScale, k, count, stream);
                ((CudaStorage)activations.Storage).MarkDeviceModified();
            }
            else GroupedNvfp4InputReuses++;
            if (work128 != null)
                fp4.GroupedGemmTma(Ptr(weights), Ptr(work128), tiles128.Count / 3, 128, outDim, k, codes, scales, rowScale, count, y, stream);
            if (work256 != null)
                fp4.GroupedGemmTma(Ptr(weights), Ptr(work256), tiles256.Count / 3, 256, outDim, k, codes, scales, rowScale, count, y, stream);
            bool grouped32 = false, grouped64 = false;
            if (GroupedNvfp4ShortGemm && fp4.HasGroupedShortGemm)
            {
                var short32 = new List<ShortExpert>();
                var short64 = new List<ShortExpert>();
                int rows32 = 0, rows64 = 0;
                for (int expert = 0; expert < planes.Length; expert++)
                {
                    int first = offsets[expert], size = offsets[expert + 1] - first;
                    if (!cuda.Nvfp4ActivationRows(size) || size >= CudaFp4Kernels.TmaMinRows) continue;
                    if (size <= 32)
                    {
                        short32.Add(new ShortExpert(planes[expert], first, size, rows32));
                        rows32 += size;
                    }
                    else
                    {
                        short64.Add(new ShortExpert(planes[expert], first, size, rows64));
                        rows64 += size;
                    }
                }
                grouped32 = TryGroupedShortGemm(fp4, short32, 32, rows32, outDim, k, codes, scales, rowScale, y, stream);
                grouped64 = TryGroupedShortGemm(fp4, short64, 64, rows64, outDim, k, codes, scales, rowScale, y, stream);
            }
            for (int expert = 0; expert < planes.Length; expert++)
            {
                int first = offsets[expert], size = offsets[expert + 1] - first;
                if (size == 0 || size >= CudaFp4Kernels.TmaMinRows) continue;
                IntPtr result = y + (nint)((long)first * outDim * sizeof(float));
                if (cuda.Nvfp4ActivationRows(size))
                {
                    if (size <= 32 ? grouped32 : grouped64) continue;
                    // The original split-K GEMM still sees the same expert and geometry. Its input planes were
                    // already quantized per row alongside the wider experts.
                    var (codeOffset, scaleOffset, rowScaleOffset) = CudaFp4Kernels.ActivationBytes(first, k);
                    CudaQuantizedOps.RunNvfp4PlanarGemm(cuda, fp4, planes[expert], codes + (nint)codeOffset, scales + (nint)scaleOffset,
                        rowScale + (nint)rowScaleOffset, result, k, outDim, size);
                }
                else
                    CudaQuantizedOps.RunResidentMatmul(cuda, cuda.Kernels, planes[expert], CudaQuantizedOps.Nvfp4PlanarType,
                        x + (nint)((long)first * k * sizeof(float)), result, k, outDim, size);
            }
            ((CudaStorage)output.Storage).MarkDeviceModified();
            GroupedNvfp4ExpertProducts++;
            return output;
        }

        // Matches TsFp4ShortExpert in the native FP4 module (the final word aligns the next pointer).
        [StructLayout(LayoutKind.Sequential)]
        private readonly record struct ShortExpert(IntPtr Weights, int First, int Rows, int ScratchRow, int Padding = 0);

        private bool TryGroupedShortGemm(CudaFp4Kernels kernels, List<ShortExpert> experts, int tileColumns, int totalRows,
            int outDim, int k, IntPtr codes, IntPtr scales, IntPtr rowScale, IntPtr output, IntPtr stream)
        {
            if (experts.Count < 4) return false;
            // Each member uses one tile of the same width, hence they all use the same split-K factor.
            int splits = kernels.Splits(outDim, k, tileColumns, 8);
            long scratchFloats = splits == 1 ? 0 : (long)splits * totalRows * outDim;
            if (scratchFloats * sizeof(float) > 64L * 1024 * 1024) return false;
            int count = splits == 1 ? 0 : CudaFp4Kernels.Tiles(outDim, tileColumns) * experts.Count;
            using var partial = scratchFloats == 0 ? null : new Tensor(Allocator, DType.Float32, scratchFloats);
            using var counters = count == 0 ? null : new Tensor(Allocator, DType.Int32, count);
            if (counters != null)
                CudaDriverApi.cuMemsetD32Async(Ptr(counters), 0, (UIntPtr)(uint)count, stream).ThrowOnError();
            byte[] bytes = MemoryMarshal.AsBytes(CollectionsMarshal.AsSpan(experts)).ToArray();
            using var descriptors = new Tensor(Allocator, DType.UInt8, bytes.Length);
            descriptors.CopyFrom(bytes);
            ((CudaStorage)descriptors.Storage).EnsureDeviceCurrent();
            kernels.GroupedShortGemm(Ptr(descriptors), experts.Count, tileColumns, outDim, k, codes, scales, rowScale, output,
                partial == null ? IntPtr.Zero : Ptr(partial), counters == null ? IntPtr.Zero : Ptr(counters), splits, stream);
            GroupedNvfp4ShortBatches++;
            return true;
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
