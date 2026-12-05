// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp.Graph;

namespace TensorSharp.Cuda;

public sealed partial class CudaGraphExecutor
{
    internal bool DeviceNvfp4Prefill { get; set; } = Environment.GetEnvironmentVariable("TS_CUDA_NVFP4_DEVICE_PREFILL") == "1";
    internal bool DeviceNvfp4ShortPrefill { get; set; } = Environment.GetEnvironmentVariable("TS_CUDA_NVFP4_DEVICE_PREFILL_SHORT") == "1";
    internal long DeviceNvfp4PrefillProducts { get; private set; }
    internal long DeviceNvfp4PrefillPlans { get; private set; }
    internal long DeviceNvfp4PrefillInputReuses { get; private set; }
    private const long PrefillSplitScratchLimit = 32L * 1024 * 1024;
    private const long PrefillAdditionalScratchLimit = 96L * 1024 * 1024;
    private DevicePrefillPlan _devicePrefillPlan;
    private readonly Dictionary<IGraphExpertWeights, DevicePrefillWeights> _devicePrefillWeights = new(ReferenceEqualityComparer.Instance);

    private sealed class DevicePrefillWeights : IDisposable
    {
        internal IntPtr[] Addresses;
        internal Tensor Pointers, Maps;
        public void Dispose() { Pointers?.Dispose(); Maps?.Dispose(); }
    }

    private sealed class DevicePrefillPlan : IDisposable
    {
        internal Tensor Ids, Counts, Offsets, Meta, Tiles128, Tiles256, Short32, Short64, Order, TokenRows, SlotRows, SmallRows;
        internal Tensor Source, Gathered, Activations;
        internal int Experts, Routes, Used, MatvecRows;
        internal Tensor[] Metadata => [Counts, Offsets, Meta, Tiles128, Tiles256, Short32, Short64, Order, TokenRows, SlotRows, SmallRows];
        internal void ForgetInput()
        {
            Gathered?.Dispose(); Gathered = null;
            Activations?.Dispose(); Activations = null;
            Source = null;
        }
        public void Dispose()
        {
            foreach (Tensor tensor in Metadata) tensor?.Dispose();
            ForgetInput();
        }
    }

    private void ReleaseDevicePrefillPlan()
    {
        _devicePrefillPlan?.Dispose();
        _devicePrefillPlan = null;
    }

    private void DisposeDevicePrefillTables()
    {
        ReleaseDevicePrefillPlan();
        foreach (DevicePrefillWeights table in _devicePrefillWeights.Values) table.Dispose();
        _devicePrefillWeights.Clear();
    }

    // Keep this in the generic MulMatId executor, rather than recognizing model names or layer numbers.
    // Unsupported formats, host-served weights, activation policies and geometry retain ExpertRoutePlan.
    // Short multi-row steps require a known sequence context. Ordinary one-row-per-sequence decode
    // retains its dispatch; prompt tails and speculative verify windows can satisfy this geometry.
    private Tensor TryDeviceNvfp4Prefill(IGraphExpertWeights set, Tensor input, Tensor ids, int used, int rows, bool mayReduceSorted)
    {
        var cuda = (CudaAllocator)Allocator;
        if (!DeviceNvfp4Prefill || DirectProducts || FloatProducts || set is IGraphHostedExperts || set.Format != 40
            || rows > 4096 || (rows < 32 && (!DeviceNvfp4ShortPrefill || rows < 2 || StepSequences < 1 || rows <= StepSequences))
            || used is < 1 or > 32 || set.Ne2 is < 1 or > 1024 || used > set.Ne2
            || set.Ne0 is < 128 or > CudaFp4Kernels.MaxQuantRowFloats || set.Ne0 % 128 != 0
            || set.Ne1 is < 16 or > 32768 || set.Ne1 % 16 != 0 || !AllF32OnDevice(input) || !input.IsContiguous()
            || !DeviceInts(ids) || ids.StorageOffset != 0 || ids.ElementCount() != ids.Storage.ElementCount
            || !_nvfp4SelectionExperts.TryGetValue(ids.Storage, out int selectedFrom) || selectedFrom != set.Ne2
            || cuda.Stream != cuda.MainStream || cuda.Nvfp4MatvecRows is < 1 or > CudaFp4Kernels.GemvMaxRows
            || !cuda.Nvfp4ActivationRows((long)rows * used) || cuda.Fp4Kernels is not { HasDevicePrefill: true } fp4)
            return null;
        long[] shape = Ne(input);
        if (shape[0] != set.Ne0 || shape[1] != 1 && shape[1] != used || shape[2] != rows || shape[3] != 1
            || ids.ElementCount() != (long)rows * used)
            return null;
        int width = (int)set.Ne0, outputWidth = (int)set.Ne1, experts = (int)set.Ne2, routes = rows * used;
        int matvecRows = cuda.Nvfp4MatvecRows;
        long q8Bytes = CudaFp4Kernels.GemvScratchBytes(experts * matvecRows, width);
        int splits32 = fp4.Splits(outputWidth, width, 32, 8), splits64 = fp4.Splits(outputWidth, width, 64, 8);
        int batch32 = ShortBatch(32, splits32), batch64 = ShortBatch(64, splits64);
        long partialFloats = Math.Max(PartialFloats(32, splits32, batch32), PartialFloats(64, splits64, batch64));
        int counterCount = Math.Max(splits32 > 1 ? batch32 * CudaFp4Kernels.Tiles(outputWidth, 32) : 0,
            splits64 > 1 ? batch64 * CudaFp4Kernels.Tiles(outputWidth, 64) : 0);
        if (batch32 < 1 || batch64 < 1 || q8Bytes + partialFloats * 4 + counterCount * 4L > PrefillAdditionalScratchLimit)
            return null;
        DevicePrefillWeights weights = GetDevicePrefillWeights(set, cuda);
        if (weights == null) return null;

        ReadNow(input);
        DevicePrefillPlan plan = GetDevicePrefillPlan(ids, routes, used, experts, matvecRows, fp4);
        bool reuse = ReuseGroupedNvfp4Input && ReferenceEquals(plan.Source, input) && plan.Activations != null;
        if (!reuse)
        {
            plan.ForgetInput();
            using Tensor flattened = input.View(rows * shape[1], width);
            plan.Gathered = Ops.IndexSelect(null, flattened, shape[1] == 1 ? plan.TokenRows : plan.SlotRows);
            var (codes, scales, rowScales) = CudaFp4Kernels.ActivationBytes(routes, width);
            plan.Activations = new Tensor(Allocator, DType.UInt8, codes + scales + rowScales);
            Launch([plan.Gathered], plan.Activations, (_, stream) => fp4.Quantize(Ptr(plan.Gathered), Ptr(plan.Activations),
                Ptr(plan.Activations) + (nint)codes, Ptr(plan.Activations) + (nint)(codes + scales), width, routes, stream));
            plan.Source = input;
        }
        else DeviceNvfp4PrefillInputReuses++;

        using var q8 = new Tensor(Allocator, DType.UInt8, q8Bytes);
        using var partial = partialFloats == 0 ? null : new Tensor(Allocator, DType.Float32, partialFloats);
        using var counters = counterCount == 0 ? null : new Tensor(Allocator, DType.Int32, counterCount);
        using var sorted = new Tensor(Allocator, DType.Float32, routes, outputWidth);
        var (codeBytes, scaleBytes, _) = CudaFp4Kernels.ActivationBytes(routes, width);
        var reads = new[] { weights.Pointers, weights.Maps, plan.Gathered, plan.Activations }.Concat(plan.Metadata).ToArray();
        var writes = new[] { sorted, q8, partial, counters }.Where(tensor => tensor != null).ToArray();
        Launch(reads, writes, (_, stream) =>
        {
            IntPtr codes = Ptr(plan.Activations), scales = codes + (nint)codeBytes, rowScale = scales + (nint)scaleBytes;
            fp4.DevicePrefillTma(Ptr(weights.Maps), Ptr(plan.Tiles128), Ptr(plan.Meta),
                CudaFp4Kernels.PrefillTileCapacity(routes, experts, 128), 128, outputWidth, width, codes, scales, rowScale, routes, Ptr(sorted), stream);
            fp4.DevicePrefillTma(Ptr(weights.Maps), Ptr(plan.Tiles256), Ptr(plan.Meta),
                CudaFp4Kernels.PrefillTileCapacity(routes, experts, 256), 256, outputWidth, width, codes, scales, rowScale, routes, Ptr(sorted), stream);
            Short(32, splits32, batch32, plan.Short32);
            Short(64, splits64, batch64, plan.Short64);
            fp4.DevicePrefillMatvec(Ptr(weights.Pointers), Ptr(plan.SmallRows), Ptr(plan.Meta), Ptr(plan.Gathered), Ptr(q8),
                Ptr(sorted), outputWidth, width, experts, matvecRows, stream);

            void Short(int tileRows, int splits, int batch, Tensor list)
            {
                for (int first = 0; first < experts; first += batch)
                    fp4.DevicePrefillShort(Ptr(weights.Pointers), Ptr(plan.Counts), Ptr(plan.Offsets), Ptr(list), Ptr(plan.Meta),
                        first, Math.Min(batch, experts - first), tileRows, outputWidth, width, codes, scales, rowScale, Ptr(sorted),
                        partial == null ? IntPtr.Zero : Ptr(partial), counters == null ? IntPtr.Zero : Ptr(counters), splits, stream);
            }
        });
        DeviceNvfp4PrefillProducts++;
        Tensor restored = RestoreExpertProductRows(sorted, plan.Order, mayReduceSorted);
        if (ReferenceEquals(restored, sorted)) return sorted.View(rows, used, outputWidth);
        using (restored) return restored.View(rows, used, outputWidth);

        int ShortBatch(int tileRows, int splits)
            => splits == 1 ? experts : (int)Math.Min(experts, PrefillSplitScratchLimit / ((long)tileRows * splits * outputWidth * 4));
        long PartialFloats(int tileRows, int splits, int batch) => splits == 1 ? 0 : (long)tileRows * splits * batch * outputWidth;
    }

    private DevicePrefillPlan GetDevicePrefillPlan(Tensor ids, int routes, int used, int experts, int matvecRows, CudaFp4Kernels fp4)
    {
        DevicePrefillPlan plan = _devicePrefillPlan;
        if (plan != null && ReferenceEquals(plan.Ids, ids) && plan.Experts == experts && plan.Routes == routes
            && plan.Used == used && plan.MatvecRows == matvecRows)
            return plan;
        ReleaseDevicePrefillPlan();
        plan = new DevicePrefillPlan { Ids = ids, Routes = routes, Used = used, Experts = experts, MatvecRows = matvecRows };
        try
        {
            plan.Counts = Ints(experts); plan.Offsets = Ints(experts + 1); plan.Meta = Ints(5);
            plan.Tiles128 = Ints(3L * CudaFp4Kernels.PrefillTileCapacity(routes, experts, 128));
            plan.Tiles256 = Ints(3L * CudaFp4Kernels.PrefillTileCapacity(routes, experts, 256));
            plan.Short32 = Ints(experts); plan.Short64 = Ints(experts);
            plan.Order = Ints(routes); plan.TokenRows = Ints(routes); plan.SlotRows = Ints(routes);
            plan.SmallRows = Ints(2L * experts * matvecRows);
            Launch([ids], plan.Metadata, (_, stream) => fp4.DevicePrefillRoutes(Ptr(ids), Ptr(plan.Counts), Ptr(plan.Offsets),
                Ptr(plan.Meta), Ptr(plan.Tiles128), Ptr(plan.Tiles256), Ptr(plan.Short32), Ptr(plan.Short64), Ptr(plan.Order),
                Ptr(plan.TokenRows), Ptr(plan.SlotRows), Ptr(plan.SmallRows), routes, experts, used, matvecRows, stream));
            _devicePrefillPlan = plan;
            DeviceNvfp4PrefillPlans++;
            return plan;
        }
        catch { plan.Dispose(); throw; }
        Tensor Ints(long count) => new(Allocator, DType.Int32, count);
    }

    private DevicePrefillWeights GetDevicePrefillWeights(IGraphExpertWeights set, CudaAllocator cuda)
    {
        var addresses = new IntPtr[(int)set.Ne2];
        // The allocator reclaims idle slots, not these resident weight slabs. Validate pointers again
        // nevertheless, so an explicit release/reload between runs cannot reuse stale tensor maps.
        for (int expert = 0; expert < addresses.Length; expert++)
        {
            IGraphWeight member;
            try { member = set.Expert(expert); }
            catch (NotSupportedException) { return null; }
            if (member == null || member.Ne0 != set.Ne0 || member.Ne1 != set.Ne1 || member.Ne2 != 1
                || !CudaQuantizedOps.TryGetNvfp4Planes(cuda, member.CacheKey, member.Data, member.Format, member.Ne0,
                    member.Ne1, member.Bytes, mayUpload: false, out addresses[expert]))
                return null;
        }
        if (_devicePrefillWeights.TryGetValue(set, out DevicePrefillWeights cached) && cached.Addresses.SequenceEqual(addresses))
            return cached;
        if (CudaGraphCapture.IsCapturing(cuda)) return null;
        var result = new DevicePrefillWeights { Addresses = addresses };
        try
        {
            byte[] pointers = MemoryMarshal.AsBytes(addresses.AsSpan()).ToArray();
            byte[] maps = CudaFp4Kernels.EncodeExpertWeights(addresses, (int)set.Ne1, (int)set.Ne0);
            result.Pointers = new Tensor(Allocator, DType.UInt8, pointers.Length);
            result.Maps = new Tensor(Allocator, DType.UInt8, maps.Length);
            result.Pointers.CopyFrom(pointers); result.Maps.CopyFrom(maps);
            ((CudaStorage)result.Pointers.Storage).EnsureDeviceCurrent();
            ((CudaStorage)result.Maps.Storage).EnsureDeviceCurrent();
            cached?.Dispose();
            _devicePrefillWeights[set] = result;
            return result;
        }
        catch { result.Dispose(); throw; }
    }
}
