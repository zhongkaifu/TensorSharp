// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using TensorSharp.Cuda.Interop;

namespace TensorSharp.Cuda;

internal sealed unsafe partial class CudaFp4Kernels
{
    private IntPtr _prefillCount, _prefillOffsets, _prefillScatter, _prefillQ81, _prefillGemv;
    private IntPtr _prefillTma128, _prefillTma256, _prefillShort32, _prefillShort64;
    internal bool HasDevicePrefill => _prefillScatter != IntPtr.Zero;

    private void InitializeDevicePrefill(CudaModule module)
    {
        _prefillCount = module.GetFunction("ts_fp4_prefill_count");
        _prefillOffsets = module.GetFunction("ts_fp4_prefill_offsets");
        _prefillScatter = module.GetFunction("ts_fp4_prefill_scatter");
        _prefillQ81 = module.GetFunction("ts_fp4_prefill_q81");
        _prefillGemv = module.GetFunction("ts_fp4_prefill_gemv");
        _prefillTma128 = module.GetFunction("ts_fp4_prefill_tma128");
        _prefillTma256 = module.GetFunction("ts_fp4_prefill_tma256");
        _prefillShort32 = module.GetFunction("ts_fp4_prefill_short32");
        _prefillShort64 = module.GetFunction("ts_fp4_prefill_short64");
        foreach (var (kernel, bytes) in new[] { (_prefillTma128, _smemTma128), (_prefillTma256, _smemTma256),
                     (_prefillShort32, _smem32), (_prefillShort64, _smem64) })
            CudaDriverApi.cuFuncSetAttribute(kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes).ThrowOnError();
    }

    internal static int PrefillTileCapacity(int routes, int experts, int tileRows) => routes / tileRows + experts;

    internal void DevicePrefillRoutes(IntPtr ids, IntPtr counts, IntPtr offsets, IntPtr meta, IntPtr tiles128,
        IntPtr tiles256, IntPtr short32, IntPtr short64, IntPtr inverse, IntPtr tokenRows, IntPtr slotRows,
        IntPtr smallRows, int routes, int experts, int used, int matvecRows, IntPtr stream)
    {
        CudaDriverApi.cuMemsetD32Async(counts, 0, (UIntPtr)(uint)experts, stream).ThrowOnError();
        void** count = stackalloc void*[] { &ids, &counts, &routes, &experts };
        Launch(_prefillCount, CeilDiv(routes, Block), 1, 1, Block, 0, stream, count);
        int wideRows = TmaWideMinRows;
        void** scan = stackalloc void*[] { &counts, &offsets, &meta, &tiles128, &tiles256, &short32, &short64,
            &smallRows, &experts, &matvecRows, &wideRows };
        Launch(_prefillOffsets, 1, 1, 1, 1, 0, stream, scan);
        void** scatter = stackalloc void*[] { &ids, &offsets, &inverse, &tokenRows, &slotRows, &routes, &used };
        Launch(_prefillScatter, (uint)experts, 1, 1, Block, 0, stream, scatter);
    }

    internal void DevicePrefillMatvec(IntPtr planes, IntPtr smallRows, IntPtr meta, IntPtr x, IntPtr scratch,
        IntPtr y, int outDim, int k, int experts, int matvecRows, IntPtr stream)
    {
        IntPtr xq = scratch, xd = scratch + (nint)((long)experts * matvecRows * k);
        void** quantize = stackalloc void*[] { &x, &smallRows, &meta, &xq, &xd, &k };
        Launch(_prefillQ81, (uint)(MultiprocessorCount * 4), 1, 1, Block, 0, stream, quantize);
        void** product = stackalloc void*[] { &planes, &smallRows, &meta, &xq, &xd, &y, &outDim, &k };
        Launch(_prefillGemv, (uint)(MultiprocessorCount * 8), 1, 1, 128, 0, stream, product);
    }

    internal void DevicePrefillTma(IntPtr weights, IntPtr tiles, IntPtr meta, int tileCapacity, int tileRows,
        int outDim, int k, IntPtr codes, IntPtr scales, IntPtr rowScale, int rows, IntPtr y, IntPtr stream)
    {
        byte* raw = stackalloc byte[TmaOperandBytes + 64];
        byte* maps = (byte*)(((nint)raw + 63) & ~(nint)63);
        EncodeTma(maps, codes, k / 2, rows, 64, (uint)tileRows, 2);
        EncodeTma(maps + 128, scales, k / 16, rows, 16, (uint)tileRows, 0);
        void** args = stackalloc void*[] { maps, &weights, &tiles, &meta, &outDim, &k, &rowScale, &y };
        bool wide = tileRows == 256;
        Launch(wide ? _prefillTma256 : _prefillTma128, (uint)tileCapacity, CeilDiv(outDim, TileRows), 1,
            wide ? 384 : 288, wide ? _smemTma256 : _smemTma128, stream, args);
    }

    internal void DevicePrefillShort(IntPtr weights, IntPtr counts, IntPtr offsets, IntPtr expertIds, IntPtr meta,
        int firstExpert, int batchExperts, int tileColumns, int outDim, int k, IntPtr codes, IntPtr scales,
        IntPtr rowScale, IntPtr y, IntPtr partial, IntPtr counters, int splits, IntPtr stream)
    {
        if (splits > 1)
            CudaDriverApi.cuMemsetD32Async(counters, 0, (UIntPtr)(uint)(batchExperts * Tiles(outDim, tileColumns)), stream).ThrowOnError();
        void** args = stackalloc void*[] { &weights, &counts, &offsets, &expertIds, &meta, &firstExpert, &outDim,
            &k, &codes, &scales, &rowScale, &y, &partial, &counters };
        bool wide = tileColumns == 64;
        Launch(wide ? _prefillShort64 : _prefillShort32, CeilDiv(outDim, TileRows), (uint)batchExperts, (uint)splits,
            Block, wide ? _smem64 : _smem32, stream, args);
    }
}
