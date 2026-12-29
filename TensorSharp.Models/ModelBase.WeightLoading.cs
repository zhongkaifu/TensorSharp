// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Models.Architecture;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.MLX;

namespace TensorSharp.Models
{

    // Reading weights out of the GGUF and getting them where the chosen backend
    // wants them: host quant buffers, CUDA / MLX / Metal / direct-CUDA device
    // preloads, gate+up fusion and requantization. All of it runs once, at load.
    public abstract partial class ModelBase
    {
        // Sparse host lookup tables can opt out of reading every row at startup.
        protected virtual bool ShouldPrefaultWeight(GgufTensorInfo info) => true;

        /// <summary>When the checkpoint is larger than the page cache can hold, the tensors still
        /// warmed in parallel before the load reads them: everything but the routed experts, which
        /// are read later and only in part (a tier's or a host cache's share).</summary>
        protected virtual bool ShouldPrefaultWeightWhenConstrained(GgufTensorInfo info)
            => !info.Name.Contains("_exps", StringComparison.Ordinal);
        /// <summary>A stage executor excludes other nodes' weights before touching their pages.</summary>
        protected virtual bool ShouldLoadWeight(GgufTensorInfo info) => true;
        protected virtual IAllocator AllocatorForWeight(string name) => _allocator;

        /// <summary>
        /// <see cref="LoadWeights"/>' page-cache warm-up started on a background thread, so the caller can make its devices
        /// while the eagerly loaded tensors are read (LoadWeights' own warm-up then finds the file warmed and returns). The
        /// caller waits for it (<see cref="JoinWeightPrefault"/>) before LoadWeights. Null where it does not apply: a node of a
        /// multi-node pipeline, whose weight ownership the mesh decides.
        /// </summary>
        protected System.Threading.Tasks.Task StartWeightPrefault()
        {
            if (_gguf == null || LayerSplitGroup != null) return null;
            return System.Threading.Tasks.Task.Run(() => _gguf.PrefaultFileCache(info => ShouldLoadWeight(info) && ShouldPrefaultWeight(info),
                ShouldPrefaultWeightWhenConstrained, logProgress: true));
        }

        /// <summary>Wait for <see cref="StartWeightPrefault"/>'s warm-up: its failure is the load's (as LoadWeights' own warm-up's
        /// would be), unless <paramref name="quiet"/> (the load already failed: the file must not close under the reads).</summary>
        protected static void JoinWeightPrefault(System.Threading.Tasks.Task prefault, bool quiet = false)
        {
            if (prefault == null) return;
            if (!quiet)
            {
                prefault.GetAwaiter().GetResult();
                return;
            }
            try { prefault.Wait(); }
            catch (Exception) { }
        }

        /// <summary>The file's Q4_K matrices are INT4 weights in groups of 256 (<see cref="GroupedInt4"/>). Read with the weights:
        /// some backends close the file once the devices hold them.</summary>
        private protected bool GroupedInt4File { get; private set; }

        protected void LoadWeights()
        {
            // Parallel page-cache warm-up first: everything below (serial
            // F32/dequant reads, mmap faults from the sharding/upload threads)
            // otherwise reads the file at one-or-two-stream speed, which is the
            // whole cold-load time on network-backed model storage.
            ReadBonsaiMetadata();
            _gguf.PrefaultFileCache(info => ShouldLoadWeight(info) && ShouldPrefaultWeight(info),
                ShouldPrefaultWeightWhenConstrained, logProgress: true);
            GroupedInt4File = GroupedInt4.AllMatricesOf(_gguf);
            Console.Write("Loading model weights...");
            var (countF32, countQuant, totalQuantBytes, totalF32Bytes, mappedQuantBytes) = LoadTensorsFrom(_gguf);
            Console.WriteLine($" done ({countF32} F32 tensors, {countQuant} quantized tensors)");
            ReportNvfp4Widening();
            ReportFp8Widening();
            AttachSidecarWeightScales();
            if (countQuant > 0)
            {
                if (mappedQuantBytes > 0)
                    Console.WriteLine($"  Quantized: {totalQuantBytes / 1024 / 1024} MB ({mappedQuantBytes / 1024 / 1024} MB file-backed), F32: {totalF32Bytes / 1024 / 1024} MB");
                else
                    Console.WriteLine($"  Quantized: {totalQuantBytes / 1024 / 1024} MB, F32: {totalF32Bytes / 1024 / 1024} MB");
            }
        }

        /// <summary>Load another GGUF's tensors under their own names (a separate MTP head file): mapped views stay
        /// owned by <paramref name="file"/>, which the caller keeps open for the model's life.</summary>
        protected void LoadAdditionalWeights(GgufFile file) => LoadAdditionalWeights(file, null);

        /// <summary><see cref="LoadAdditionalWeights(GgufFile)"/> with each tensor under the name <paramref name="rename"/> gives
        /// it (null: the tensor is not loaded): a drafter file's tensors in the trunk's own naming (a family-block drafter's stages
        /// as layers past the stack), classified, stacked and placed as the trunk's own are. The file's single shard is read by
        /// the tensors' offsets; mapped views stay owned by <paramref name="file"/>, which the caller keeps open.</summary>
        protected void LoadAdditionalWeights(GgufFile file, Func<string, string> rename)
        {
            ArgumentNullException.ThrowIfNull(file);
            // The file's pages in parallel first, as LoadWeights warms the model's: the reads below and the first use of the
            // mapped views (a drafter's first draft uploads its stages' experts) otherwise fault the file in at one stream's speed
            // (DeepSeek V4.1's 7.6 GB Q8_0 DSpark drafter: a first request's draft took 7.6 s on four A40s, page cache cold).
            file.PrefaultFileCache(info =>
            {
                string name = rename == null ? info.Name : rename(info.Name);
                if (name == null) return false;
                var named = new GgufTensorInfo { Name = name, Shape = info.Shape, Type = info.Type, Offset = info.Offset };
                return ShouldLoadWeight(named) && ShouldPrefaultWeight(named);
            }, logProgress: false);
            _additionalFiles.Add(file);
            var (f32, quant, quantBytes, _, _) = LoadTensorsFrom(file, rename);
            Console.WriteLine($"  {System.IO.Path.GetFileName(file.FilePaths[0])}: {f32} F32 and {quant} quantized tensors ({quantBytes / 1024 / 1024} MB).");
            ReportFp8Widening();
        }

        /// <summary>The files whose tensors the model loaded beside its own (a separate draft head).</summary>
        private readonly List<GgufFile> _additionalFiles = new();

        /// <summary>The file, the model's own or one loaded beside it, that holds a weight's mapped bytes, and where in it: what the
        /// loaders read a device's weights from. A draft head of its own file was left to its first draft step, which copied its
        /// experts out of the mapping (0.7 s on an A40 for Mistral 5's 3.5 GB head).</summary>
        private protected bool TryResolveMapped(IntPtr data, long bytes, out GgufFile file, out long offset)
        {
            if (_gguf != null && _gguf.TryResolveMapped(data, bytes, out file, out offset)) return true;
            foreach (GgufFile beside in _additionalFiles)
                if (beside.TryResolveMapped(data, bytes, out file, out offset)) return true;
            (file, offset) = (null, 0);
            return false;
        }

        private (int F32, int Quant, long QuantBytes, long F32Bytes, long MappedBytes) LoadTensorsFrom(GgufFile file, Func<string, string> rename = null)
        {
            int countF32 = 0;
            int countQuant = 0;
            long totalQuantBytes = 0;
            long totalF32Bytes = 0;
            long mappedQuantBytes = 0;
            bool tryMmap = CanUseFileMappedQuantizedWeights;
            foreach (var kv in file.Tensors)
            {
                // The file reads by the stored tensor; the model keeps it under its own name (rename).
                var stored = kv.Value;
                var info = stored;
                if (rename != null)
                {
                    string renamed = rename(stored.Name);
                    if (renamed == null) continue;
                    info = new GgufTensorInfo { Name = renamed, Shape = stored.Shape, Type = stored.Type, Offset = stored.Offset };
                }
                if (!ShouldLoadWeight(info)) continue;
                // A block-scaled FP8 weight's scale grid is read with its weight (LoadBlockScaledFp8).
                if (IsFp8ScaleGrid(file, stored)) continue;
                long byteCount = file.GetTensorByteCount(stored);

                if (info.Type == GgmlTensorType.F8_E4M3)
                {
                    if (LoadBlockScaledFp8(file, stored, info) is { } widened)
                    {
                        _quantWeights[info.Name] = widened;
                        countQuant++;
                        totalQuantBytes += widened.RawBytes;
                    }
                    else
                    {
                        countF32++;
                        totalF32Bytes += info.NumElements * 4;
                    }
                    continue;
                }

                if (info.Type is GgmlTensorType.PQ2_0 or GgmlTensorType.PTQ1_0)
                {
                    QuantizedWeight converted = LoadBonsaiQuantizedWeight(info);
                    _quantWeights[info.Name] = converted;
                    countQuant++;
                    totalQuantBytes += converted.RawBytes;
                    continue;
                }

                if (IsQuantizedLinearWeight(info))
                {
                    if (IsGgmlBackend)
                        EnsureQuantBackendAvailable();

                    long ne0 = (long)info.Shape[0];
                    long ne1 = (long)info.Shape[1];

                    if (info.Shape.Length == 3 && info.Name.Contains("_exps."))
                    {
                        // 3D MoE expert tensor: split into per-expert 2D quantized weights.
                        // Also build a single stacked-along-experts view that the fused
                        // MoE prefill kernel can hand to ggml_mul_mat_id directly.
                        int numExperts = (int)info.Shape[2];
                        long perExpertBytes = byteCount / numExperts;
                        string baseName = info.Name;
                        if (baseName.EndsWith(".weight"))
                            baseName = baseName.Substring(0, baseName.Length - 7);

                        if (tryMmap && file.TryGetTensorDataPointer(stored, out IntPtr mappedTensorPtr))
                        {
                            for (int e = 0; e < numExperts; e++)
                            {
                                IntPtr expertPtr = new IntPtr(mappedTensorPtr.ToInt64() + e * perExpertBytes);
                                string expertName = $"{baseName}.{e}.weight";
                                _quantWeights[expertName] = QuantizedWeight.CreateExternalView(
                                    expertPtr, perExpertBytes, (int)info.Type, ne0, ne1, file);
                                _stackedExpertMemberNames.Add(expertName);
                            }
                            // Free zero-cost stacked view: same bytes the per-expert
                            // views point into, owner is the GgufFile mmap.
                            _stackedExpertWeights[info.Name] = new StackedExpertWeights(
                                mappedTensorPtr, (int)info.Type, ne0, ne1, numExperts,
                                byteCount, isExternalView: true, ownerToken: file,
                                ownedBuffer: IntPtr.Zero);
                            mappedQuantBytes += byteCount;
                        }
                        else
                        {
                            // Non-mmap path: keep the bulk buffer alive as the
                            // owning storage, and make per-expert views into it
                            // instead of memcpy'ing into per-expert buffers. This
                            // lets us expose a stacked-experts view for free at
                            // the cost of an extra strong reference held by the
                            // stacked weight (no memory duplication).
                            IntPtr bulkPtr = QuantizedWeight.AllocateBuffer(byteCount);
                            file.ReadTensorDataToNative(stored, bulkPtr, byteCount);

                            var stacked = new StackedExpertWeights(
                                bulkPtr, (int)info.Type, ne0, ne1, numExperts,
                                byteCount, isExternalView: false, ownerToken: null,
                                ownedBuffer: bulkPtr);
                            _stackedExpertWeights[info.Name] = stacked;

                            for (int e = 0; e < numExperts; e++)
                            {
                                IntPtr expertPtr = new IntPtr(bulkPtr.ToInt64() + e * perExpertBytes);
                                string expertName = $"{baseName}.{e}.weight";
                                _quantWeights[expertName] = QuantizedWeight.CreateExternalView(
                                    expertPtr, perExpertBytes, (int)info.Type, ne0, ne1, stacked);
                                _stackedExpertMemberNames.Add(expertName);
                            }
                        }
                        countQuant += numExperts;
                        totalQuantBytes += byteCount;
                    }
                    else if (info.Type == GgmlTensorType.NVFP4 && WidensNvfp4ToF16(_backend))
                    {
                        QuantizedWeight widened = LoadNvfp4AsF16(file, stored, byteCount, ne0, ne1);
                        _quantWeights[info.Name] = widened;
                        countQuant++;
                        totalQuantBytes += widened.RawBytes;
                        _nvfp4Widened++;
                        _nvfp4WidenedBytes += byteCount;
                    }
                    else
                    {
                        if (tryMmap && file.TryGetTensorDataPointer(stored, out IntPtr mappedTensorPtr))
                        {
                            _quantWeights[info.Name] = QuantizedWeight.CreateExternalView(
                                mappedTensorPtr, byteCount, (int)info.Type, ne0, ne1, file);
                            mappedQuantBytes += byteCount;
                        }
                        else
                        {
                            IntPtr ptr = QuantizedWeight.AllocateBuffer(byteCount);
                            file.ReadTensorDataToNative(stored, ptr, byteCount);
                            _quantWeights[info.Name] = new QuantizedWeight(ptr, byteCount, (int)info.Type, ne0, ne1);
                        }
                        countQuant++;
                        totalQuantBytes += byteCount;
                    }
                }
                else
                {
                    long numElements = info.NumElements;

                    long[] ggufShape = new long[info.Shape.Length];
                    for (int i = 0; i < info.Shape.Length; i++)
                        ggufShape[i] = (long)info.Shape[i];

                    long[] tsShape = new long[ggufShape.Length];
                    for (int i = 0; i < ggufShape.Length; i++)
                        tsShape[i] = ggufShape[ggufShape.Length - 1 - i];

                    var tensor = new Tensor(AllocatorForWeight(info.Name), DType.Float32, tsShape);
                    IntPtr destPtr = GetStoragePtr(tensor);

                    if (info.Type == GgmlTensorType.F32)
                    {
                        file.ReadTensorDataToFloat32Native(stored, destPtr, numElements);
                    }
                    else
                    {
                        IntPtr tempPtr = QuantizedWeight.AllocateBuffer(byteCount);
                        try
                        {
                            file.ReadTensorDataToNative(stored, tempPtr, byteCount);
                            NativeDequant.DequantizeToFloat32Native((int)info.Type, tempPtr, destPtr, numElements);
                        }
                        finally { QuantizedWeight.FreeBuffer(tempPtr); }
                    }

                    _weights[info.Name] = tensor;

                    countF32++;
                    totalF32Bytes += numElements * 4;
                }
            }
            return (countF32, countQuant, totalQuantBytes, totalF32Bytes, mappedQuantBytes);
        }

        // ---------------------------------------------------------------- block-scaled FP8 weights

        /// <summary>
        /// A block-scaled FP8 weight <c>X.weight</c>: F8_E4M3 codes [ne0, ne1] beside <c>X.scale</c>, a grid [ne0 / c, ne1 / r]
        /// with one scale per [c, r] tile (Magnitude's GGUFs, magnitudedev/magnitude inference/docs/precision.md, "Block-scaled
        /// FP8 weights"): I8 bytes b, the scale 2^(b - 127) (UE8M0; DeepSeek V4.1's DSpark drafter, 32 x 32 tiles), or F32
        /// scales; no grid, scale 1. A value is its code times its tile's scale, one F32 product, exact for UE8M0 bytes up to 246.
        /// ggml has no block-scaled FP8 matmul (its F8_E4M3 takes no scales, and a tile's scale varies along the product's
        /// reduction), so the weight loads widened: as F16 when every product is an F16 value (an E4M3 code has 4 significant
        /// bits), else as BF16 when every one is a BF16 value, else as F32 - each exact, every backend's matmul. 2-D weights;
        /// a stacked F8 expert tensor is refused, naming it. Returns the widened weight, or null where the backend keeps the
        /// weight as an F32 tensor (<see cref="IsQuantizedLinearWeight"/> declined the half type), already stored.
        /// </summary>
        private QuantizedWeight LoadBlockScaledFp8(GgufFile file, GgufTensorInfo stored, GgufTensorInfo info)
        {
            if (info.Shape.Length != 2)
                throw new NotSupportedException($"{info.Name}: a {info.Shape.Length}-D F8_E4M3 tensor is not supported (block-scaled FP8 weights load as 2-D matrices).");
            long ne0 = (long)info.Shape[0], ne1 = (long)info.Shape[1], count = ne0 * ne1;
            GgufTensorInfo grid = Fp8ScaleGridOf(file, stored);
            long g0 = 1, g1 = 1;
            if (grid != null)
            {
                if (grid.Shape.Length != 2 || (grid.Type != GgmlTensorType.I8 && grid.Type != GgmlTensorType.F32))
                    throw new NotSupportedException($"{info.Name}: its scale grid {grid.Name} is {grid.Type} [{string.Join(", ", grid.Shape)}], not an I8 (UE8M0) or F32 grid of two extents.");
                g0 = (long)grid.Shape[0];
                g1 = (long)grid.Shape[1];
                if (g0 <= 0 || g1 <= 0 || ne0 % g0 != 0 || ne1 % g1 != 0 || !BitOperations.IsPow2(ne0 / g0) || !BitOperations.IsPow2(ne1 / g1))
                    throw new NotSupportedException($"{info.Name}: [{ne0}, {ne1}] is not whole power-of-two tiles of its grid {grid.Name} [{g0}, {g1}].");
            }
            long tile0 = ne0 / g0, tile1 = ne1 / g1;
            var scales = new float[g0 * g1];
            if (grid == null)
                scales[0] = 1f;
            else
            {
                long gridBytes = file.GetTensorByteCount(grid);
                IntPtr raw = QuantizedWeight.AllocateBuffer(gridBytes);
                try
                {
                    file.ReadTensorDataToNative(grid, raw, gridBytes);
                    unsafe
                    {
                        for (long i = 0; i < scales.Length; i++)
                        {
                            float v;
                            if (grid.Type == GgmlTensorType.I8)
                            {
                                int b = ((byte*)raw)[i];
                                if (b > 246)
                                    throw new NotSupportedException($"{info.Name}: UE8M0 scale byte {b} in {grid.Name} is above 246, where E4M3 products leave F32's range.");
                                v = MathF.ScaleB(1f, b - 127);
                            }
                            else
                            {
                                v = ((float*)raw)[i];
                                if (!float.IsFinite(v))
                                    throw new NotSupportedException($"{info.Name}: a scale in {grid.Name} is not finite.");
                            }
                            scales[i] = v;
                        }
                    }
                }
                finally { QuantizedWeight.FreeBuffer(raw); }
            }

            IntPtr codes = QuantizedWeight.AllocateBuffer(count);
            float[] values = new float[count];
            try
            {
                file.ReadTensorDataToNative(stored, codes, count);
                float[] e4m3 = E4M3Values;
                Parallel.For(0, ne1, row =>
                {
                    unsafe
                    {
                        byte* src = (byte*)codes + row * ne0;
                        long scaleRow = row / tile1 * g0;
                        long at = row * ne0;
                        for (long col = 0; col < ne0; col++)
                        {
                            float code = e4m3[src[col]];
                            if (float.IsNaN(code))
                                throw new NotSupportedException($"{info.Name}: an E4M3 code is NaN (row {row}, column {col}).");
                            values[at + col] = code * scales[scaleRow + col / tile0];
                        }
                    }
                });
            }
            finally { QuantizedWeight.FreeBuffer(codes); }

            // The narrowest exact type.
            bool f16 = true, bf16 = true;
            for (long i = 0; i < count && (f16 || bf16); i++)
            {
                float v = values[i];
                if (f16 && (float)(System.Half)v != v) f16 = false;
                if (bf16 && (BitConverter.SingleToUInt32Bits(v) & 0xFFFFu) != 0) bf16 = false;
            }
            GgmlTensorType half = f16 ? GgmlTensorType.F16 : bf16 ? GgmlTensorType.BF16 : GgmlTensorType.F32;
            _fp8Widened++;
            _fp8WidenedBytes += count + (grid != null ? file.GetTensorByteCount(grid) : 0);
            _fp8WidenedTo[half] = _fp8WidenedTo.GetValueOrDefault(half) + 1;
            var asHalf = new GgufTensorInfo { Name = info.Name, Shape = info.Shape, Type = half, Offset = info.Offset };
            if (half != GgmlTensorType.F32 && IsQuantizedLinearWeight(asHalf))
            {
                IntPtr dst = QuantizedWeight.AllocateBuffer(count * sizeof(ushort));
                unsafe
                {
                    ushort* d = (ushort*)dst;
                    if (half == GgmlTensorType.F16)
                        Parallel.For(0, ne1, row =>
                        {
                            long at = row * ne0;
                            for (long col = 0; col < ne0; col++) d[at + col] = BitConverter.HalfToUInt16Bits((System.Half)values[at + col]);
                        });
                    else
                        Parallel.For(0, ne1, row =>
                        {
                            long at = row * ne0;
                            for (long col = 0; col < ne0; col++) d[at + col] = (ushort)(BitConverter.SingleToUInt32Bits(values[at + col]) >> 16);
                        });
                }
                return new QuantizedWeight(dst, count * sizeof(ushort), (int)half, ne0, ne1);
            }
            var tensor = new Tensor(AllocatorForWeight(info.Name), DType.Float32, new[] { ne1, ne0 });
            Marshal.Copy(values, 0, GetStoragePtr(tensor), checked((int)count));
            _weights[info.Name] = tensor;
            return null;
        }

        /// <summary>The F32 value of each E4M3 byte (OCP FP8 E4M3: bias 7, no infinities, S.1111.111 NaN).</summary>
        private static readonly float[] E4M3Values = BuildE4M3Values();

        private static float[] BuildE4M3Values()
        {
            var table = new float[256];
            for (int b = 0; b < 256; b++)
            {
                int sign = b >> 7, exp = (b >> 3) & 0xF, man = b & 7;
                float v = exp == 0xF && man == 7 ? float.NaN
                    : exp == 0 ? MathF.ScaleB(man / 8f, -6)
                    : MathF.ScaleB(1f + man / 8f, exp - 7);
                table[b] = sign != 0 ? -v : v;
            }
            return table;
        }

        /// <summary>The scale grid <c>X.scale</c> of a block-scaled FP8 weight <c>X.weight</c> in <paramref name="file"/>, or
        /// null.</summary>
        private static GgufTensorInfo Fp8ScaleGridOf(GgufFile file, GgufTensorInfo weight)
        {
            const string suffix = ".weight";
            if (weight.Type != GgmlTensorType.F8_E4M3 || !weight.Name.EndsWith(suffix, StringComparison.Ordinal)) return null;
            return file.Tensors.TryGetValue(weight.Name[..^suffix.Length] + ".scale", out var grid) ? grid : null;
        }

        /// <summary>Whether <paramref name="tensor"/> is the scale grid of a block-scaled FP8 weight in the same file.</summary>
        private static bool IsFp8ScaleGrid(GgufFile file, GgufTensorInfo tensor)
        {
            const string suffix = ".scale";
            return tensor.Name.EndsWith(suffix, StringComparison.Ordinal)
                && file.Tensors.TryGetValue(tensor.Name[..^suffix.Length] + ".weight", out var weight)
                && weight.Type == GgmlTensorType.F8_E4M3;
        }

        private int _fp8Widened;
        private long _fp8WidenedBytes;
        private readonly Dictionary<GgmlTensorType, int> _fp8WidenedTo = new();

        /// <summary>Name the FP8 widening once a load did it.</summary>
        private void ReportFp8Widening()
        {
            if (_fp8Widened == 0) return;
            Console.WriteLine($"  F8_E4M3: {_fp8Widened} block-scaled FP8 weights ({_fp8WidenedBytes / 1048576} MB of codes and scales) " +
                $"widened exactly at load: {string.Join(", ", _fp8WidenedTo.Select(kv => $"{kv.Value} as {kv.Key}"))}.");
            _fp8Widened = 0;
            _fp8WidenedBytes = 0;
            _fp8WidenedTo.Clear();
        }

        // ---------------------------------------------------------------- NVFP4 on backends without its matmul

        /// <summary>
        /// Backends with no NVFP4 matmul: ggml-metal refuses NVFP4 MUL_MAT and GET_ROWS (ggml-metal-device.m), and MLX has no
        /// NVFP4 kernel (it had dequantized the weights to F32 and dropped their <c>.scale</c> sidecars). Their NVFP4 matrices
        /// load as F16, exactly: a value is an E2M1 code (at most 12, two significant bits) times a UE4M3 sub-block scale times
        /// 1/2 (four significant bits, 2^-10 .. 240), at most six significant bits within F16's range. The per-tensor
        /// <c>.scale</c> stays the output multiplier it is for NVFP4 (<see cref="QuantizedWeight.Scale"/>), as llama.cpp applies it.
        /// </summary>
        internal static bool WidensNvfp4ToF16(BackendType backend) => backend is BackendType.GgmlMetal or BackendType.Mlx;

        private int _nvfp4Widened;
        private long _nvfp4WidenedBytes;

        /// <summary>An NVFP4 [ne0, ne1] matrix as an F16 <see cref="QuantizedWeight"/> holding the same values.</summary>
        private static QuantizedWeight LoadNvfp4AsF16(GgufFile file, GgufTensorInfo info, long byteCount, long ne0, long ne1)
        {
            long count = ne0 * ne1;
            IntPtr raw = QuantizedWeight.AllocateBuffer(byteCount);
            try
            {
                file.ReadTensorDataToNative(info, raw, byteCount);
                return new QuantizedWeight(WidenNvfp4ToF16(raw, count), count * sizeof(ushort), (int)GgmlTensorType.F16, ne0, ne1);
            }
            finally
            {
                QuantizedWeight.FreeBuffer(raw);
            }
        }

        /// <summary><paramref name="count"/> NVFP4 values at <paramref name="nvfp4"/> as a new buffer of F16 (see
        /// <see cref="WidensNvfp4ToF16"/>): ggml's dequantization, then each value's F16, which equals it.</summary>
        internal static unsafe IntPtr WidenNvfp4ToF16(IntPtr nvfp4, long count)
        {
            const int rowValues = 1 << 16;   // whole NVFP4 blocks (64 values) per pass
            IntPtr f16 = QuantizedWeight.AllocateBuffer(count * sizeof(ushort));
            long rowBytes = NativeDequant.RowSize((int)GgmlTensorType.NVFP4, rowValues);
            float[] values = ArrayPool<float>.Shared.Rent(rowValues);
            try
            {
                for (long done = 0; done < count; done += rowValues)
                {
                    int n = (int)Math.Min(rowValues, count - done);
                    NativeDequant.DequantizeToFloat32((int)GgmlTensorType.NVFP4, nvfp4 + (nint)(done / rowValues * rowBytes), values, 0, n);
                    System.Numerics.Tensors.TensorPrimitives.ConvertToHalf(values.AsSpan(0, n), new Span<System.Half>((System.Half*)f16 + done, n));
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(values);
            }
            return f16;
        }

        /// <summary>Name the NVFP4 widening's cost once a load did it (a fast path that declines says what runs instead).</summary>
        private void ReportNvfp4Widening()
        {
            if (_nvfp4Widened == 0) return;
            Console.Error.WriteLine($"  NVFP4: {_backend} has no NVFP4 matmul, so {_nvfp4Widened} NVFP4 weights run as F16 " +
                $"({_nvfp4WidenedBytes / 1048576} MB of NVFP4 held as {_nvfp4WidenedBytes * 32 / 9 / 1048576} MB of F16). The values are " +
                "exact; the weights take 3.6x the memory and bandwidth of NVFP4 kernels.");
        }

        protected void PrepareCudaQuantizedWeightsForInference()
        {
            if (_backend == BackendType.Mlx)
            {
                PrepareMlxQuantizedWeightsForInference();
                return;
            }

            if (_backend == BackendType.Cuda)
            {
                PrepareDirectCudaQuantizedWeightsForInference();
                return;
            }

            if (_backend == BackendType.GgmlMetal)
            {
                PrepareGgmlMetalQuantizedWeightsForInference();
                return;
            }

            // GgmlCuda and GgmlVulkan share this path: the preload below goes through
            // the backend-agnostic GGML device buffer API (TSGgml_PreloadQuantizedWeight),
            // which gives both discrete-GPU backends device-resident weights.
            if ((_backend != BackendType.GgmlCuda && _backend != BackendType.GgmlVulkan) ||
                _cudaQuantWeightsPrepared || _quantWeights.Count == 0)
                return;

            EnsureQuantBackendAvailable();

            var deviceWeights = new List<GgmlWeightFile>();
            var pieces = new List<GgmlWeightFilePiece>();
            var names = new List<string>();
            var filePaths = new List<string>();
            var filePathIndex = new Dictionary<string, int>(StringComparer.Ordinal);
            int PathOf(GgufFile file)
            {
                string path = file.FilePaths[0];
                if (!filePathIndex.TryGetValue(path, out int index))
                {
                    filePathIndex[path] = index = filePaths.Count;
                    filePaths.Add(path);
                }
                return index;
            }
            foreach (var kv in _quantWeights)
            {
                string weightName = kv.Key;
                QuantizedWeight qw = kv.Value;

                if (!qw.HasHostData)
                    continue;

                // Skip weights the model serves device-resident by another route
                // (e.g. MoE per-expert split views that are covered by the stacked
                // expert device buffer). Preloading them here would put a second,
                // redundant copy of every expert byte in VRAM. The host view is
                // left intact so the stacked path / any per-op fallback can still
                // reach the bytes (and lazily upload on demand if ever needed).
                if (!ShouldPreloadCudaQuantWeightToDevice(weightName))
                    continue;

                // llama.cpp keeps token_embd on the host (its CPU_Mapped model
                // buffer): embedding lookup is a row gather, and when the quant
                // type has no device get_rows kernel Embedding() always serves it
                // from the retained host copy, so a device copy would be pure
                // VRAM waste (521 MB for Qwen3.6-27B's 248320x5120 Q3_K table).
                // Tied-output models matmul against token_embd through its device
                // cache key, so the skip requires a separate output.weight.
                if (string.Equals(weightName, "token_embd.weight", StringComparison.Ordinal)
                    && !CanUseGgmlQuantizedGetRows(qw.GgmlType)
                    && (_quantWeights.ContainsKey("output.weight") || _weights.ContainsKey("output.weight")))
                    continue;

                // LAYER SPLIT: each weight goes to the GPU that owns its layer, and to no other: its host copy may be
                // released once that one holds it. Weights that are NOT preloaded (the stacked experts, vetoed by
                // ShouldPreloadCudaQuantWeightToDevice) keep their host views and are bound lazily by the native binder on
                // whichever rank is active when their layer runs, so they distribute across the GPUs for free.
                int rank = LayerSplitDegree > 1 ? PreloadRankForWeight(weightName) : 0;
                IntPtr cacheKey = qw.EnsureDeviceCacheKey();
                // All together (GgmlWeightFiles): the weights the model files hold as they are, and the parts of those fused at
                // load, straight from the files, in contiguous per-thread ranges, the mapping never touched; one no file holds
                // (a converted copy) from its host bytes, by the same readers. The fused ones were copied together in host
                // memory first and uploaded one at a time from this thread: 0.3 + 0.6 s of an A40 VM's start for Gemma 4 E4B's
                // 2.4 GiB of them.
                IntPtr host = qw.HostAddress;
                int pathIndex = -1;
                long offset = 0;
                bool packed = false;
                if (qw.IsFileBacked && _gguf != null && TryResolveMapped(host, qw.RawBytes, out GgufFile file, out offset))
                {
                    pathIndex = PathOf(file);
                    packed = ReadsPackedInt4(weightName, qw);
                }
                else if (!ShouldRetainCudaHostQuantWeight(weightName) && qw.TryGetFileRanges(_gguf, out var ranges))
                {
                    pathIndex = GgmlWeightFile.Pieced;
                    long at = 0;
                    foreach (var (part, partOffset, partBytes) in ranges)
                    {
                        pieces.Add(new GgmlWeightFilePiece(deviceWeights.Count, PathOf(part), partOffset, at, partBytes, 0, 0, pieces.Count));
                        at += partBytes;
                    }
                }
                else
                    host = qw.Data;
                deviceWeights.Add(new GgmlWeightFile(cacheKey, host, qw.RawBytes, qw.GgmlType, qw.Ne0, qw.Ne1, 1, rank,
                    pathIndex, offset, packed));
                names.Add(weightName);
            }

            _cudaQuantWeightsPrepared = true;
            if (deviceWeights.Count > 0)
            {
                _deferredWeightFiles = new DeferredWeightFiles(deviceWeights, pieces, names, filePaths);
                // A family that uploads more weights after its plan (a runtime family's routed experts) sends these with them,
                // as one batch: its plan counts them as pending (DeferredWeightFileBytes).
                if (!DefersWeightFileUpload)
                    UploadDeferredWeightFiles(Array.Empty<GgmlWeightFile>(), Array.Empty<string>());
                return;
            }

            CompleteFusionCopies();
            bool mapped = false;
            foreach (QuantizedWeight qw in _quantWeights.Values)
                if (qw.HasExternalHostView) { mapped = true; break; }
            if (!mapped)
                _gguf?.Dispose();
        }

        /// <summary>The weights the GGML preload has bound to no device yet (see <see cref="DefersWeightFileUpload"/>): ranges of
        /// the model files, weights fused out of several of them (<paramref name="Pieces"/>), and host copies no file holds.</summary>
        private sealed record DeferredWeightFiles(List<GgmlWeightFile> Weights, List<GgmlWeightFilePiece> Pieces, List<string> Names,
            List<string> Paths);

        private DeferredWeightFiles _deferredWeightFiles;

        /// <summary>Whether the GGML preload leaves its weights for <see cref="UploadDeferredWeightFiles"/>, which a
        /// family calls after its plan with the weights the plan places (one batch takes every weight: its readers run the
        /// whole load's file ranges in file order, and the page-cache rule judges the whole load).</summary>
        private protected virtual bool DefersWeightFileUpload => false;

        /// <summary>Whether the family's graphs read this weight only in products that take INT8 activations a token
        /// (<see cref="TensorSharp.Graph.GraphProgram.TokenInt8Activations"/>): the upload then makes the packed copy those read
        /// (<see cref="GgmlWeightFile.Packed"/>) in place of the file's bytes.</summary>
        private protected virtual bool ReadsPackedInt4(string weightName, QuantizedWeight weight) => false;

        /// <summary>The bytes the deferred weights will take on device slot <paramref name="rank"/> (0 when none wait).</summary>
        private protected long DeferredWeightFileBytes(int rank)
        {
            long bytes = 0;
            if (_deferredWeightFiles != null)
                foreach (GgmlWeightFile w in _deferredWeightFiles.Weights)
                    if (w.Rank == rank) bytes += w.Bytes;
            return bytes;
        }

        /// <summary>
        /// Upload the deferred weights and <paramref name="more"/> (whose <see cref="GgmlWeightFile.Path"/> index
        /// <paramref name="morePaths"/>) in one <see cref="GgmlWeightFiles"/> batch; returns the batch's result for
        /// <paramref name="more"/> alone (its <c>Resident</c> flags in their order), or null when there was nothing to upload.
        /// A deferred weight its device did not take keeps its host copy (the host-gather fallbacks serve it); the others
        /// release theirs unless the family retains them.
        /// </summary>
        private protected GgmlWeightFilesResult? UploadDeferredWeightFiles(IReadOnlyList<GgmlWeightFile> more, IReadOnlyList<string> morePaths)
        {
            DeferredWeightFiles deferred = _deferredWeightFiles;
            _deferredWeightFiles = null;
            if ((deferred == null || deferred.Weights.Count == 0) && more.Count == 0)
                return null;
            var weights = new List<GgmlWeightFile>(deferred?.Weights ?? new List<GgmlWeightFile>());
            var paths = new List<string>(deferred?.Paths ?? new List<string>());
            var pathIndex = new Dictionary<string, int>(StringComparer.Ordinal);
            for (int i = 0; i < paths.Count; i++) pathIndex[paths[i]] = i;
            foreach (GgmlWeightFile w in more)
            {
                int path = -1;
                if (w.Path >= 0 && !pathIndex.TryGetValue(morePaths[w.Path], out path))
                {
                    pathIndex[morePaths[w.Path]] = path = paths.Count;
                    paths.Add(morePaths[w.Path]);
                }
                weights.Add(w with { Path = path });
            }
            int first = deferred?.Weights.Count ?? 0;
            GgmlWeightFilesResult uploaded = GgmlWeightFiles.Upload(weights,
                (IReadOnlyList<GgmlWeightFilePiece>)deferred?.Pieces ?? Array.Empty<GgmlWeightFilePiece>(), paths, WeightFileReaderCount,
                HostMappedWeightBytes(), Config?.Architecture ?? _backend.ToString());
            if (deferred != null)
            {
                long preloadedBytes = 0;
                int preloadedCount = 0;
                for (int i = 0; i < deferred.Names.Count; i++)
                {
                    string weightName = deferred.Names[i];
                    QuantizedWeight qw = _quantWeights[weightName];
                    if (!uploaded.Resident[i])
                    {
                        // The device did not take it in one buffer (ggml-vulkan's per-buffer limit): the host copy stays and
                        // the model's host-gather fallbacks serve it.
                        qw.MarkDevicePreloadTooLarge();
                        Console.WriteLine(
                            $"  {weightName}: {qw.RawBytes / 1024 / 1024} MB is not held by the {_backend} device's cache; keeping host copy (device lookups fall back to host).");
                        continue;
                    }
                    preloadedBytes += qw.RawBytes;
                    preloadedCount++;
                    if (!ShouldRetainCudaHostQuantWeight(weightName))
                        qw.ReleaseHostData();
                }
                // What the host serves (an offloaded layer's fused projections) reads its bytes while the files are mapped.
                CompleteFusionCopies();
                bool mapped = false;
                foreach (QuantizedWeight qw in _quantWeights.Values)
                    if (qw.HasExternalHostView) { mapped = true; break; }
                if (!mapped && more.Count == 0)
                    _gguf?.Dispose();
                if (preloadedCount > 0)
                    Console.WriteLine($"  Device-resident quantized weights: {preloadedBytes / 1024 / 1024} MB across {preloadedCount} tensors");
            }
            var resident = new bool[more.Count];
            long moreBytes = 0;
            for (int i = 0; i < more.Count; i++)
                if (resident[i] = uploaded.Resident[first + i]) moreBytes += more[i].Bytes;
            return new GgmlWeightFilesResult(resident, resident.Count(r => r), moreBytes, uploaded.DroppedPageCache);
        }

        private void PrepareMlxQuantizedWeightsForInference()
        {
            if (_mlxQuantWeightsPrepared || _quantWeights.Count == 0)
                return;

            if (_allocator is not MlxAllocator mlxAllocator)
                return;

            long fallbackBytes = MlxHostFallbackQuantizedBytes();
            long nativeBytes = MlxNativePreloadableQuantizedBytes();
            if (fallbackBytes > 0)
            {
                Console.WriteLine(
                    $"  MLX eager quantized preload: {nativeBytes / 1024 / 1024} MB native-capable weights will be device-resident; " +
                    $"{fallbackBytes / 1024 / 1024} MB fallback quantized weights remain file-backed.");
            }

            bool offloadEnabled = MoeExpertOffload.IsEnabled;
            long preloadedBytes = 0;
            int preloadedCount = 0;
            long deferredBytes = 0;
            int deferredCount = 0;
            long zeroCopyExpertBytes = 0;
            int zeroCopyExpertCount = 0;
            long fallbackExpertBytes = 0;
            int fallbackExpertCount = 0;
            int mappedHostViews = 0;
            long regroupedQ6KBytes = 0;
            int regroupedQ6KCount = 0;
            foreach (QuantizedWeight qw in _quantWeights.Values)
            {
                if (qw.HasExternalHostView)
                    mappedHostViews++;
            }

            // Routed-expert stacks in one of MLX's own layouts, on a model whose tensor executor runs its experts from the
            // stack (PreloadsExpertStacksOnMlx): ONE device copy of each stack, made here in place of its members' copies. A
            // decode row's gathered products and a prompt's per-expert slices read it; the members' host views are released.
            var expertStacks = new List<(StackedExpertWeights Stack, QuantizedWeight[] Members)>();
            var servedByStack = new HashSet<string>(StringComparer.Ordinal);
            if (!offloadEnabled && PreloadsExpertStacksOnMlx)
            {
                foreach (var (stackName, stacked) in _stackedExpertWeights)
                {
                    if (!MlxQuantizedOps.IsStackedExpertFormat(stacked.GgmlType)) continue;
                    string baseName = stackName.EndsWith(".weight", StringComparison.Ordinal) ? stackName[..^7] : stackName;
                    var members = new QuantizedWeight[stacked.NumExperts];
                    bool all = true;
                    for (int e = 0; e < members.Length && all; e++)
                    {
                        string memberName = $"{baseName}.{e}.weight";
                        all = _quantWeights.TryGetValue(memberName, out members[e]) && members[e].HasHostData
                            && ShouldPreloadMlxQuantWeightToDevice(memberName, members[e]);
                    }
                    if (!all) continue;
                    expertStacks.Add((stacked, members));
                    for (int e = 0; e < members.Length; e++) servedByStack.Add($"{baseName}.{e}.weight");
                }
            }

            foreach (var kv in _quantWeights)
            {
                string weightName = kv.Key;
                QuantizedWeight qw = kv.Value;
                if (!qw.HasHostData || servedByStack.Contains(weightName))
                    continue;

                // Skip weights the model keeps off the device or serves by another
                // route (e.g. the routed experts of a host-offloaded layer).
                // Preloading them here would put a second, redundant copy of the
                // bytes in unified memory. The host view is left intact so a
                // per-op path can still lazily upload them on first use.
                if (!ShouldPreloadMlxQuantWeightToDevice(weightName, qw))
                    continue;

                bool isExpert = offloadEnabled && MoeExpertOffload.IsExpertWeightName(weightName);
                bool canPreload = MlxQuantizedOps.CanPreloadQuantizedType(qw.GgmlType);
                bool preloadCopies = canPreload && MlxQuantizedOps.PreloadDuplicatesHostMemory(qw.GgmlType, qw.RawBytes);

                if (isExpert && !canPreload)
                {
                    // Host-fallback expert (e.g. IQ1_S / IQ2_XS / IQ1_M in
                    // Nemotron's UD-IQ2_XXS): matmul runs the host-side
                    // dequant path and never enters the MLX cache. Track for
                    // accounting only.
                    IntPtr cacheKey = qw.EnsureDeviceCacheKey();
                    MoeExpertOffload.RegisterOffloadable(cacheKey);
                    if (qw.HasExternalHostView)
                        MoeExpertOffload.AdvisePagesNotNeeded(qw.Data, qw.RawBytes);
                    fallbackExpertBytes += qw.RawBytes;
                    fallbackExpertCount++;
                    continue;
                }

                if (isExpert && canPreload && preloadCopies)
                {
                    // Repack-kernel expert (Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 /
                    // MXFP4 / Q4_K / Q5_K). The MLX preload
                    // would allocate fresh MLX-managed memory and double the
                    // residency cost; offload bypasses that by deferring the
                    // upload to first use and bounding total residency via the
                    // LRU. This is where the offload mechanism produces the
                    // largest measured memory savings.
                    IntPtr cacheKey = qw.EnsureDeviceCacheKey();
                    MoeExpertOffload.RegisterOffloadable(cacheKey);
                    if (qw.HasExternalHostView)
                        MoeExpertOffload.AdvisePagesNotNeeded(qw.Data, qw.RawBytes);
                    deferredBytes += qw.RawBytes;
                    deferredCount++;
                    continue;
                }

                if (isExpert && canPreload && !preloadCopies)
                {
                    // Raw-wrap kernel expert (Q6_K, IQ2_XXS / IQ2_S /
                    // IQ3_S / IQ4_XS). The
                    // MLX preload does NOT allocate fresh memory — it just
                    // wraps the GGUF mmap pointer as an MLX array. The
                    // baseline preload path's qw.ReleaseHostData() call after
                    // upload already issues madvise(DONTNEED) on the mmap
                    // region, letting the OS evict page-cache pages between
                    // accesses. Routing these experts through the offload LRU
                    // instead would just churn MlxArray wrappers without any
                    // memory-residency win, and on Apple Silicon makes
                    // measured RSS WORSE because lazy wrappers prevent the
                    // OS from settling its page-cache eviction policy.
                    //
                    // → Fall through to the baseline-preload path below.
                    zeroCopyExpertBytes += qw.RawBytes;
                    zeroCopyExpertCount++;
                }

                if (!canPreload)
                    continue;

                IntPtr preloadKey = qw.EnsureDeviceCacheKey();
                MlxQuantizedOps.PreloadQuantizedWeight(
                    mlxAllocator,
                    preloadKey,
                    qw.Data,
                    qw.GgmlType,
                    qw.Ne0,
                    qw.Ne1,
                    qw.RawBytes);

                preloadedBytes += qw.RawBytes;
                preloadedCount++;
                if (qw.GgmlType == (int)GgmlTensorType.Q6_K && MlxQuantizedOps.Q6KUsesAffine8(qw.RawBytes))
                {
                    regroupedQ6KBytes += qw.RawBytes;
                    regroupedQ6KCount++;
                }

                // Repack quants (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/MXFP4/Q4_K/Q5_K)
                // were materialised into a fresh MLX-allocator MTLBuffer in
                // the preload above. The original GGUF/host bytes are now
                // redundant — releasing them frees the source view and
                // (when external) lets the OS reclaim those mmap pages.
                //
                // Raw-wrap quants (Q6_K, IQ2_XXS, IQ2_S, IQ3_S, IQ4_XS,
                // IQ4_NL) are wrapped zero-copy via
                // mlx_array_new_data_managed → MTLBuffer-with-bytes-no-copy
                // pointing at the GGUF mmap. They MUST keep that mmap
                // alive — calling ReleaseHostData here would (a) lose the
                // host pointer that MLX is reading from, (b) invoke
                // madvise(MADV_DONTNEED) on still-active model pages,
                // forcing the kernel to re-read them from disk on every
                // forward pass.
                bool wasMappedView = qw.HasExternalHostView;
                if (preloadCopies)
                {
                    qw.ReleaseHostData();
                    if (wasMappedView)
                        mappedHostViews--;
                }
            }

            var repackedStacks = new HashSet<StackedExpertWeights>();
            foreach (var (stacked, members) in expertStacks)
            {
                MlxQuantizedOps.PreloadQuantizedWeight(mlxAllocator, stacked.CacheKey, stacked.Data, stacked.GgmlType,
                    stacked.PerExpertNe0, stacked.PerExpertNe1 * stacked.NumExperts, stacked.TotalRawBytes);
                if (MlxQuantizedOps.PreloadDuplicatesHostMemory(stacked.GgmlType, stacked.TotalRawBytes))
                    repackedStacks.Add(stacked);
                preloadedBytes += stacked.TotalRawBytes;
                preloadedCount++;
                foreach (QuantizedWeight member in members)
                {
                    bool wasMappedView = member.HasExternalHostView;
                    member.ReleaseHostData();
                    if (wasMappedView)
                        mappedHostViews--;
                }
            }
            if (expertStacks.Count > 0)
                Console.WriteLine($"  MLX routed experts: {expertStacks.Count} stacks device-resident as one copy each (gathered decode products).");

            // Stacked-experts views are lazily uploaded by the batched-MoE matmul
            // path (no explicit preload). Register them as offloadable so any
            // repack-kernel batched-MoE uploads are governed by the LRU. For
            // raw-wrap kernel stacked views (the common case — IQ2_XXS, Q6_K
            // etc.) the LRU does no harm because no MLX-allocator memory is
            // duplicated, and the registration is essentially a no-op there.
            if (offloadEnabled)
            {
                foreach (var stacked in _stackedExpertWeights.Values)
                    MoeExpertOffload.RegisterOffloadable(stacked.CacheKey);
            }

            if (regroupedQ6KCount > 0)
            {
                // Not a lossless reinterpretation like the other repacks; say so.
                Console.WriteLine(
                    $"  Q6_K: {regroupedQ6KCount} tensors ({regroupedQ6KBytes / 1024 / 1024} MB) regrouped to MLX 8-bit affine " +
                    "for MLX's quantized kernels, within half an 8-bit step per weight (TS_MLX_Q6K_AFFINE8=1, or past the raw kernels' 2 GB limit; otherwise Q6_K stays exact).");
            }

            _mlxQuantWeightsPrepared = true;
            // Keep the GGUF mmap alive whenever any quantized weight still has a
            // file-backed view — both the existing fallback path (unpreloadable
            // types) AND the offload path (expert weights with retained host
            // pointers) need it to remain mapped.
            if (mappedHostViews == 0 && preloadedCount > 0)
                _gguf?.Dispose();
            else if (_gguf != null && string.Equals(
                Environment.GetEnvironmentVariable("TS_MLX_MLOCK_GGUF") ?? "1", "1", StringComparison.Ordinal))
            {
                // Pin the GGUF mmap region in physical RAM. Without this,
                // macOS treats file-backed pages as evictable and the kernel
                // throws model weights into the page cache between forward
                // passes — every subsequent layer page-faults them back from
                // disk and inference collapses to ~0.3 tok/s.
                //
                // mlx_set_wired_limit only governs MLX-allocator MTLBuffer
                // residency, not arbitrary mmap'd pages, so MTLBuffer-backed
                // zero-copy wrappers (CreateIq4XsRawWeight etc.) need this
                // explicit mlock too. Opt out via TS_MLX_MLOCK_GGUF=0.
                // Only the tensors MLX still reads from the file: those preloaded
                // into device buffers had their pages released above, and locking
                // the whole file would fault them back in and wire them twice.
                var retained = new List<(IntPtr, long)>();
                foreach (var (name, weight) in _quantWeights)
                {
                    if (weight.HasExternalHostView && !IsHostOnlyWeight(name))
                        retained.Add((weight.Data, weight.RawBytes));
                }
                foreach (StackedExpertWeights stacked in _stackedExpertWeights.Values)
                {
                    if (stacked.IsExternalView && !repackedStacks.Contains(stacked))
                        retained.Add((stacked.Data, stacked.TotalRawBytes));
                }
                if (retained.Count > 0 && _gguf.TryLockRanges(retained))
                {
                    Console.WriteLine(
                        $"  GGUF mmap pinned via mlock: {_gguf.LockedRangeBytes / 1024 / 1024} MB still read from the file " +
                        "(set TS_MLX_MLOCK_GGUF=0 to disable).");
                }
                else if (retained.Count > 0)
                {
                    Console.WriteLine(
                        $"  GGUF mlock failed (errno={_gguf.LastLockError}); inference may swap under memory pressure. " +
                        "Set TS_MLX_MLOCK_GGUF=0 to suppress this message.");
                }
            }

            if (preloadedCount > 0 || deferredCount > 0 || zeroCopyExpertCount > 0 || fallbackExpertCount > 0)
            {
                var snapshot = mlxAllocator.GetMemorySnapshot();
                Console.WriteLine(
                    $"  MLX resident quantized weights: {preloadedBytes / 1024 / 1024} MB across {preloadedCount} tensors " +
                    $"(active {snapshot.ActiveBytes / 1024 / 1024} MB, cache {snapshot.CacheBytes / 1024 / 1024} MB, peak {snapshot.PeakBytes / 1024 / 1024} MB)");
                if (deferredCount > 0 || zeroCopyExpertCount > 0 || fallbackExpertCount > 0)
                {
                    long capMb = MoeExpertOffload.MaxCacheBytes / 1024 / 1024;
                    long totalExpertMb = (deferredBytes + zeroCopyExpertBytes + fallbackExpertBytes) / 1024 / 1024;
                    int totalExpertCount = deferredCount + zeroCopyExpertCount + fallbackExpertCount;
                    Console.WriteLine(
                        $"  MoE expert weights detected: {totalExpertMb} MB across {totalExpertCount} tensors " +
                        $"(TS_MLX_EXPERT_OFFLOAD_MB={(offloadEnabled ? capMb.ToString() : "0")})");
                    if (deferredCount > 0)
                    {
                        Console.WriteLine(
                            $"    Offload-LRU: {deferredBytes / 1024 / 1024} MB / {deferredCount} tensors are " +
                            $"repack-kernel quants (LRU bounds MLX-allocator residency to ~{capMb} MB).");
                    }
                    if (zeroCopyExpertCount > 0)
                    {
                        Console.WriteLine(
                            $"    Zero-copy preload: {zeroCopyExpertBytes / 1024 / 1024} MB / {zeroCopyExpertCount} tensors are " +
                            $"raw-wrap kernel quants (no MLX allocator copy; baseline madvise upfront, OS page-cache evicts cold pages).");
                    }
                    if (fallbackExpertCount > 0)
                    {
                        Console.WriteLine(
                            $"    Host fallback: {fallbackExpertBytes / 1024 / 1024} MB / {fallbackExpertCount} tensors use " +
                            $"unpreloadable quant types (matmul runs via host-side dequant; OS page cache governs residency).");
                    }
                }
                MlxBackend.ClearCache();
            }
        }

        // GGML_METAL doesn't perform an eager device upload — weights are
        // wrapped as MTLBuffer pointers around the GGUF mmap via
        // ggml_backend_dev_buffer_from_host_ptr, so they already live in
        // unified memory at zero extra bytes. The wrapper itself, cached
        // in the native g_host_buffer_cache, can still keep Metal's claim
        // on those pages and prevent the OS from paging them out. When
        // TS_MLX_EXPERT_OFFLOAD_MB is set, we register expert host pointers
        // with the native cache so it LRU-bounds their MTLBuffer wrappers
        // and frees the oldest ones when the budget is exceeded.
        private void PrepareGgmlMetalQuantizedWeightsForInference()
        {
            if (_quantWeights.Count == 0)
                return;

            EnsureQuantBackendAvailable();
            EnableHostExpertIoForCpuMoe();

            if (!MoeExpertOffload.IsEnabled)
                return;

            long offloadedBytes = 0;
            int offloadedCount = 0;
            foreach (var kv in _quantWeights)
            {
                QuantizedWeight qw = kv.Value;
                if (!qw.HasHostData)
                    continue;
                if (!MoeExpertOffload.IsExpertWeightName(kv.Key))
                    continue;
                GgmlBasicOps.RegisterOffloadable(qw.Data);
                offloadedBytes += qw.RawBytes;
                offloadedCount++;
            }

            // The native MoE FFN kernels look up each expert weight via
            // try_get_cacheable_tensor_buffer keyed by `data` — the GGUF
            // mmap pointer. The stacked-experts view points at the SAME
            // bytes (its Data is the start of the 3D GGUF tensor, which is
            // also the first per-expert tile's address), so the per-expert
            // RegisterOffloadable above already covers it. We do not
            // register stacked.Data separately because doing so would
            // double-count the resident bytes.

            if (offloadedCount > 0)
            {
                GgmlBasicOps.SetOffloadableBudget(MoeExpertOffload.MaxCacheBytes);
                long capMb = MoeExpertOffload.MaxCacheBytes / 1024 / 1024;
                Console.WriteLine(
                    $"  GGML_METAL MoE expert offload: {offloadedBytes / 1024 / 1024} MB across {offloadedCount} tensors registered " +
                    $"(LRU cap {capMb} MB, set TS_MLX_EXPERT_OFFLOAD_MB=0 to disable)");
            }
        }

        /// <summary>Diagnostic (TS_CUDA_LOG_VRAM=1): logs dedicated-VRAM free/used at
        /// <paramref name="label"/> when the active allocator is the direct-CUDA one.</summary>
        internal static void LogCudaVram(IAllocator allocator, string label)
        {
            if (allocator is CudaAllocator cuda)
                cuda.LogVram(label);
        }

        /// <summary>Diagnostic (TS_CUDA_LOG_VRAM=1): logs the model allocator's
        /// dedicated-VRAM free/used at <paramref name="label"/>.</summary>
        public void LogVramSnapshot(string label) => LogCudaVram(_allocator, label);

        /// <summary>
        /// Any model whose routed experts run on the host (--n-cpu-moe / --cpu-moe)
        /// reads them through the explicitly read host expert cache when the model
        /// does not fit in RAM: cold experts then arrive by parallel pread instead of
        /// page faults inside the compute team, and prefill streams them straight into
        /// the accelerator's staging memory. A model that fits keeps the mapping, whose
        /// page cache already holds every expert after the first touch.
        /// <c>TS_HOST_MOE_IO_CACHE_GB</c> forces a budget (0 turns it off).
        /// </summary>
        private void EnableHostExpertIoForCpuMoe()
        {
            if (!MoeOffload.IsEnabled || _gguf == null || _hostExpertIoBases != null)
                return;
            long hostBytes = 0;
            foreach (var kv in _stackedExpertWeights)
                if (MoeOffload.IsOffloadedExpertWeightName(kv.Key))
                    hostBytes += kv.Value.TotalRawBytes;
            if (hostBytes <= 0)
                return;
            long? requested = HostExpertIoBudgetOverride(Environment.GetEnvironmentVariable("TS_HOST_MOE_IO_CACHE_GB"));
            long budget;
            if (requested is long r)
                budget = r;
            else
            {
                long ram = (long)GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
                long reserve = Math.Max(8L << 30, ram / 6);
                long modelBytes = 0;
                foreach (string f in _gguf.FilePaths)
                    try { modelBytes += TensorSharp.Runtime.ModelFileLength.Of(f); } catch (System.IO.IOException) { }
                if (ram <= 0 || modelBytes <= ram - reserve)
                    return;                                   // fits: the page cache serves it
                budget = Math.Min(hostBytes, Math.Max(0, (ram - reserve - (modelBytes - hostBytes)) / 4 * 3));
            }
            if (budget > 0 && EnableHostExpertIo(budget))
                Console.WriteLine($"  MoE CPU offload: host experts ({hostBytes / 1e9:F1} GB) are read with explicit I/O " +
                    $"into a {budget / 1e9:F1} GB host expert cache (TS_HOST_MOE_IO_CACHE_GB overrides; 0 reads the mapping).");
        }

        /// <summary>What the model reads through its file mappings after the load (host-only tables, host experts): the room a
        /// load's page-cache rule leaves (<see cref="MappedTableWarm.DropsUploadedPageCache"/>).</summary>
        private protected virtual long HostMappedWeightBytes() => 0;

        /// <summary>Reader threads of a load's file uploads (the legacy DeepSeek loader's measured count).</summary>
        private protected static int WeightFileReaderCount => Math.Clamp(Environment.ProcessorCount, 1, 16);

        private void PrepareDirectCudaQuantizedWeightsForInference()
        {
            if (_cudaQuantWeightsPrepared || _quantWeights.Count == 0)
                return;

            if (_allocator is not CudaAllocator cudaAllocator)
                return;

            cudaAllocator.LogVram("before direct-CUDA quant weight preload");
            RefuseQuantizedWeightsThatCannotFit(cudaAllocator);

            // When CUDA kernels are unavailable (PTX load failed), device-side
            // quantized matmul/embedding will fail and every op falls back to
            // the CPU dequant path.  Keep all host data alive in that case.
            bool kernelsAvailable = CudaQuantizedOps.AreKernelsAvailable(cudaAllocator);

            long preloadedBytes = 0;
            int preloadedCount = 0;
            int mappedHostViews = 0;
            foreach (QuantizedWeight qw in _quantWeights.Values)
            {
                if (qw.HasExternalHostView)
                    mappedHostViews++;
            }

            // The weights the model files hold as they are go to their devices straight from the files, all together, after
            // the others (CudaQuantizedOps.PreloadQuantizedWeightsFromFiles: contiguous per-thread file ranges, the mapping
            // never touched); their host views are released after that.
            var fileWeights = new List<CudaFileWeight>();
            var fileNames = new List<string>();
            foreach (var kv in _quantWeights)
            {
                var qw = kv.Value;
                if (!qw.HasHostData || !CudaQuantizedOps.SupportsQuantizedType(qw.GgmlType))
                    continue;
                // A weight the model serves from host memory (a planned expert offload's experts outside the tier, a
                // host-only table) keeps its host view.
                if (!ShouldPreloadDirectCudaWeight(kv.Key))
                    continue;

                IntPtr cacheKey = qw.EnsureDeviceCacheKey();
                // Under layer split the weight belongs to its layer's GPU.
                var owner = AllocatorForWeight(kv.Key) as CudaAllocator ?? cudaAllocator;
                if (qw.IsFileBacked && _gguf != null && CudaQuantizedOps.TakesFileUpload(qw.GgmlType, qw.Ne0)
                    && TryResolveMapped(qw.Data, qw.RawBytes, out GgufFile file, out long offset))
                {
                    fileWeights.Add(new CudaFileWeight(owner, cacheKey, qw.GgmlType, qw.Ne0, qw.Ne1, qw.RawBytes, file.FilePaths[0], offset));
                    fileNames.Add(kv.Key);
                    continue;
                }
                CudaQuantizedOps.PreloadQuantizedWeight(
                    owner,
                    cacheKey,
                    qw.Data,
                    qw.GgmlType,
                    qw.Ne0,
                    qw.Ne1,
                    qw.RawBytes);
                preloadedBytes += qw.RawBytes;
                preloadedCount++;

                bool wasMappedView = qw.HasExternalHostView;
                if (kernelsAvailable && !ShouldRetainCudaHostQuantWeight(kv.Key))
                {
                    qw.ReleaseHostData();
                    if (wasMappedView)
                        mappedHostViews--;
                }
            }
            if (fileWeights.Count > 0)
            {
                long fileBytes = 0;
                foreach (CudaFileWeight w in fileWeights) fileBytes += w.RawBytes;
                CudaQuantizedOps.PreloadQuantizedWeightsFromFiles(fileWeights, WeightFileReaderCount,
                    MappedTableWarm.DropsUploadedPageCache(fileBytes, HostMappedWeightBytes()), Config?.Architecture ?? "cuda");
                foreach (string name in fileNames)
                {
                    var qw = _quantWeights[name];
                    preloadedBytes += qw.RawBytes;
                    preloadedCount++;
                    bool wasMappedView = qw.HasExternalHostView;
                    if (kernelsAvailable && !ShouldRetainCudaHostQuantWeight(name))
                    {
                        qw.ReleaseHostData();
                        if (wasMappedView)
                            mappedHostViews--;
                    }
                }
            }

            _cudaQuantWeightsPrepared = true;
            if (mappedHostViews == 0)
                _gguf?.Dispose();

            if (preloadedCount > 0)
                Console.WriteLine($"  Direct CUDA resident quantized weights: {preloadedBytes / 1024 / 1024} MB across {preloadedCount} tensors (host copies released)");

            cudaAllocator.LogVram("after direct-CUDA quant weight preload");
        }

        /// <summary>
        /// Refuse, before uploading any of them, quantized weights that cannot fit their devices' free memory: each device
        /// is asked for its own share (one device holds the whole model; a layer split's GPUs each hold their layers',
        /// AllocatorForWeight). GLM-5.3-Flash (~180 GB) on a 45 GB A40 uploaded for minutes and then aborted the process on
        /// a CUDA out-of-memory with a core dump. Only the weights are counted, so a model that could fit is never refused
        /// here; a later out-of-memory stays the genuine error it is. Every weight used to be counted against the first
        /// device, so a layer split of a model no one GPU holds (Qwen3.8-Flash-Next's 35 GB of weights over two 24 GB GPUs)
        /// was refused.
        /// </summary>
        private void RefuseQuantizedWeightsThatCannotFit(CudaAllocator allocator)
        {
            // What the preload uploads: a model that leaves weights in host memory (planned expert offload) is not
            // refused for them.
            var needed = new Dictionary<CudaAllocator, long>();
            foreach (var (name, qw) in _quantWeights)
                if (qw.HasHostData && CudaQuantizedOps.SupportsQuantizedType(qw.GgmlType) && ShouldPreloadDirectCudaWeight(name))
                {
                    CudaAllocator owner = AllocatorForWeight(name) as CudaAllocator ?? allocator;
                    needed[owner] = needed.GetValueOrDefault(owner) + qw.RawBytes;
                }
            foreach (var (owner, bytes) in needed)
            {
                long free, total;
                try { (free, total) = owner.GetMemoryInfo(); }
                catch (Exception) { continue; }   // unknown: the upload itself decides
                if (bytes <= free)
                    continue;
                throw new ModelLoadRefusedException(
                    $"the model's quantized weights need {bytes >> 20} MiB of CUDA device {owner.DeviceId}'s memory and it has " +
                    $"{free >> 20} MiB free of {total >> 20} MiB" +
                    (needed.Count == 1 ? ". The cuda backend keeps the whole model on that device; use --layer-split N or --tp N " +
                        "for several GPUs, " : "; ") +
                    "use --backend ggml_cuda or a smaller quantization.");
            }
        }

        // TS_GGML_RETAIN_HOST_WEIGHTS=1 keeps every quantized weight's host copy
        // alive after the device preload instead of releasing it. Costs the model's
        // full host footprint in RAM; diagnostic/workaround knob for any native
        // path that still reads weight bytes through the original host pointer
        // after preload (symptom: memcpy access violation on first forward).
        private static readonly bool s_retainAllHostQuantWeights =
            Environment.GetEnvironmentVariable("TS_GGML_RETAIN_HOST_WEIGHTS") == "1";

        protected virtual bool ShouldRetainCudaHostQuantWeight(string weightName)
        {
            return s_retainAllHostQuantWeights ||
                string.Equals(weightName, "token_embd.weight", StringComparison.Ordinal) ||
                string.Equals(weightName, "per_layer_token_embd.weight", StringComparison.Ordinal);
        }

        /// <summary>
        /// Whether <paramref name="weightName"/> should get its own device-resident
        /// copy during <see cref="PrepareCudaQuantizedWeightsForInference"/> (the
        /// <c>ggml_cuda</c> backend). Defaults to true. Models whose CUDA decode and
        /// prefill paths serve MoE experts exclusively through the stacked-expert
        /// device buffer override this to return false for the per-expert split
        /// views, avoiding a second full copy of the experts in VRAM.
        ///
        /// Overrides MUST keep the <see cref="MoeCpuOffloadConfig"/> term: a routed
        /// expert belonging to a <c>--n-cpu-moe</c> layer is multiplied on the host
        /// and uploading it would spend exactly the VRAM the flag exists to save.
        /// </summary>
        /// <summary>
        /// GPU that should hold <paramref name="weightName"/> under a layer split.
        /// Default 0 (everything on the first GPU); a model that splits overrides
        /// this to return the rank owning the weight's layer. Only consulted when
        /// <see cref="LayerSplitDegree"/> &gt; 1.
        /// </summary>
        protected virtual int PreloadRankForWeight(string weightName) => 0;

        /// <summary>Whether the direct cuda backend's preload uploads <paramref name="weightName"/> (default: every weight it
        /// supports; a model that serves some weights from host memory leaves them out).</summary>
        protected virtual bool ShouldPreloadDirectCudaWeight(string weightName) => true;

        protected virtual bool ShouldPreloadCudaQuantWeightToDevice(string weightName)
            => !MoeOffload.IsOffloadedExpertWeightName(weightName);

        /// <summary>
        /// Per-weight veto for the eager MLX quantized preload
        /// (<see cref="PrepareMlxQuantizedWeightsForInference"/>). Models whose
        /// MLX forward keeps a weight off the device or serves it by another route
        /// (e.g. the routed experts of a host-offloaded layer) override this to
        /// return false for those names, avoiding a second full copy of the
        /// bytes in unified memory. Skipped weights
        /// keep their host data, so any per-op fallback still lazily uploads
        /// them on first use.
        /// </summary>
        protected virtual bool ShouldPreloadMlxQuantWeightToDevice(string weightName, QuantizedWeight weight)
            => !IsHostOnlyWeight(weightName);

        /// <summary>A weight the host reads on demand without binding it to an accelerator.</summary>
        protected virtual bool IsHostOnlyWeight(string name) => false;

        /// <summary>Whether this model's MLX execution runs routed experts in MLX's own quantized layouts from one device copy
        /// of each stack (the shared runtime's tensor executor: gathered decode products, a prompt's per-expert slices), so the
        /// loader preloads the stacks in place of their members. Default: no (the members' own copies).</summary>
        protected virtual bool PreloadsExpertStacksOnMlx => false;

        protected bool CanUseGgmlQuantizedGetRows(int ggmlType)
        {
            if (!IsGgmlBackend)
                return false;

            // Q1_0 is deliberately gathered from the mmap on the host. It is only
            // used by embedding tables, so this moves a few KiB per prompt while
            // avoiding backend-specific get_rows coverage gaps for the new format.
            // The large Q1_0 projection matrices still stay device-resident and use
            // the optimized mul_mat kernels.
            if ((GgmlTensorType)ggmlType == GgmlTensorType.Q1_0)
                return false;

            if (_backend != BackendType.GgmlCuda)
                return true;

            // ggml-cuda's get_rows kernel only implements the legacy round-number
            // quant types (see ExternalProjects/ggml/src/ggml-cuda/getrows.cu:
            // ggml_cuda_get_rows_switch_src0_type). k-quants such as Q6_K are NOT
            // supported and abort at runtime, so they must fall back to the host
            // dequant path (PopulateQuantizedRows). Keep this list in sync with the
            // upstream kernel's supported src0 types.
            return ((GgmlTensorType)ggmlType) switch
            {
                GgmlTensorType.Q4_0 => true,
                GgmlTensorType.Q4_1 => true,
                GgmlTensorType.Q5_0 => true,
                GgmlTensorType.Q5_1 => true,
                GgmlTensorType.Q8_0 => true,
                _ => false,
            };
        }

        /// <summary>
        /// Bytes of anonymous memory NOT allocated because a fusion that needed a copy
        /// was declined. Reported once per load so the trade is visible rather than
        /// silent; see <see cref="AllowWeightFusionCopies"/>.
        /// </summary>
        protected long DeclinedFusionCopyBytes { get; private set; }

        /// <summary>Fusions declined because joining the sources would have required a copy.</summary>
        protected int DeclinedFusionCopyCount { get; private set; }

        /// <summary>
        /// Fuse for a caller that has NO separate-weights fallback: always produces a
        /// tensor, by view when the sources are adjacent and by copy when they are not.
        /// This is the default because declining without a fallback leaves the consumer
        /// with no weight at all -- see the SupportsSplitGateUpFfn warning below, which
        /// is what that failure looks like.
        /// </summary>
        protected bool TryCreateFusedQuantizedWeight(out QuantizedWeight fused, params QuantizedWeight[] weights)
            => TryCreateFusedQuantizedWeight(separatePathAvailable: false, out fused, weights);

        /// <summary>
        /// Fuse, optionally declining the anonymous copy when the caller can run the
        /// sources separately instead.
        /// </summary>
        /// <param name="separatePathAvailable">
        /// True only where the caller has been VERIFIED to work with the fused tensor
        /// absent -- SeparateQkv in the fused decode kernels, SupportsSplitGateUpFfn for
        /// the FFN, the four source weights for the recurrent pack. Where it is false the
        /// copy is taken regardless of policy, because the alternative is a model that
        /// loads and then generates nonsense.
        /// </param>
        protected bool TryCreateFusedQuantizedWeight(
            bool separatePathAvailable, out QuantizedWeight fused, params QuantizedWeight[] weights)
        {
            if (CanUseFileMappedQuantizedWeights && QuantizedWeight.TryCreateConcatenatedView(out fused, weights))
                return true;

            // The free view was not available -- the sources are not adjacent in the
            // mapping, or one of them is itself a copy. Building the fused tensor now
            // means duplicating already-mapped bytes into anonymous memory, which on a
            // phone is charged against the jetsam limit. Decline and let the caller use
            // its separate-weights path.
            if (separatePathAvailable && !AllowWeightFusionCopies)
            {
                long bytes = 0;
                for (int i = 0; i < weights.Length; i++)
                    bytes += weights[i].RawBytes;
                DeclinedFusionCopyBytes += bytes;
                DeclinedFusionCopyCount++;
                fused = null;
                return false;
            }

            // While a load's fusions are batched, a weight fused out of the file's mapping has no bytes of its own yet
            // (CompleteFusionCopies).
            if (_unfilledFusions != null && QuantizedWeight.TryConcatDeferred(weights, out fused))
            {
                _unfilledFusions.Add(fused);
                return true;
            }
            fused = QuantizedWeight.ConcatOrCreateCopy(weights);
            return true;
        }

        /// <summary>The weights an open batch fused without reading their bytes, or null outside a batch.</summary>
        private List<QuantizedWeight> _unfilledFusions;

        /// <summary>
        /// Batch the fusion copies from here to <see cref="CompleteFusionCopies"/>: a fused projection whose sources lie
        /// apart in the file is made without its bytes, which are read when the batch completes, all the batch's by several
        /// workers (or by whoever asks for one weight's before that: <see cref="QuantizedWeight.Data"/>). Gemma 4 E4B Q8_0
        /// joins 24 Q/K/V triples and 42 gate/up pairs, 2.8 GB: copied one after another they took 1.8 s of a 3.6 s decoder
        /// load (RTX PRO 4000 host, warm page cache), each copy faulting its fresh pages in on one thread. A load that
        /// uploads its weights from the files (<see cref="UploadDeferredWeightFiles"/>) keeps the batch open until then: a
        /// weight its device took straight from the file is never copied at all.
        /// </summary>
        protected void BeginFusionCopies() => _unfilledFusions ??= new List<QuantizedWeight>();

        /// <summary>Close the batch without reading its weights' bytes (the load failed while fusing).</summary>
        protected void AbandonFusionCopies() => _unfilledFusions = null;

        /// <summary>Read the bytes of the weights fused since <see cref="BeginFusionCopies"/> that still need them and close
        /// the batch (<see cref="QuantizedWeight.FillAll"/>). A failed read fails the load.</summary>
        protected void CompleteFusionCopies()
        {
            List<QuantizedWeight> fused = _unfilledFusions;
            _unfilledFusions = null;
            if (fused == null || fused.Count == 0)
                return;
            long started = System.Diagnostics.Stopwatch.GetTimestamp();
            long total = QuantizedWeight.FillAll(fused);
            if (total > 0)
                TensorSharp.Runtime.StartupTimeline.Add("fused projections: copied", started, total);
        }

        /// <summary>
        /// Fuse <c>blk.{layer}.attn_q/k/v.weight</c> into <c>blk.{layer}.attn_qkv.weight</c>
        /// ([Q | K | V] output rows), removing the sources. Quantized sources fuse only
        /// when they share a type, an input width AND a per-tensor sidecar scale: one
        /// fused tensor carries a single <see cref="QuantizedWeight.Scale"/>, which is
        /// propagated to it, so q/k/v with different NVFP4 scale2 values stay separate
        /// and run through the scale-aware per-projection path instead of silently
        /// losing two of their scales. F32 sources (no scale) always fuse. Returns
        /// false, leaving the sources in place, when the layer cannot be fused.
        /// </summary>
        protected bool TryFuseQkvWeights(int layer)
        {
            string qName = $"blk.{layer}.attn_q.weight";
            string kName = $"blk.{layer}.attn_k.weight";
            string vName = $"blk.{layer}.attn_v.weight";
            string qkvName = $"blk.{layer}.attn_qkv.weight";
            // Bonsai2 PRISM: rows concatenate only where the three read the same rotated (or unrotated) input.
            if (BonsaiHadamard != null && !BonsaiHadamard.CanFuseProjections(qName, kName, vName))
                return false;

            if (_quantWeights.TryGetValue(qName, out var qw) &&
                _quantWeights.TryGetValue(kName, out var kw) &&
                _quantWeights.TryGetValue(vName, out var vw))
            {
                if (qw.GgmlType != kw.GgmlType || kw.GgmlType != vw.GgmlType ||
                    qw.Ne0 != kw.Ne0 || kw.Ne0 != vw.Ne0 ||
                    qw.Scale != kw.Scale || kw.Scale != vw.Scale)
                    return false;
                if (!TryCreateFusedQuantizedWeight(out QuantizedWeight fusedWeight, qw, kw, vw))
                    return false;

                fusedWeight.Scale = qw.Scale;
                var members = new[] { (qName, qw.Ne1), (kName, kw.Ne1), (vName, vw.Ne1) };
                _quantWeights[qkvName] = fusedWeight;
                _quantWeights.Remove(qName); qw.Dispose();
                _quantWeights.Remove(kName); kw.Dispose();
                _quantWeights.Remove(vName); vw.Dispose();
                OnFusedProjectionCreated(qkvName, members);
                return true;
            }

            if (_weights.TryGetValue(qName, out var qf) &&
                _weights.TryGetValue(kName, out var kf) &&
                _weights.TryGetValue(vName, out var vf))
            {
                int qDim = (int)qf.Sizes[0], kDim = (int)kf.Sizes[0], vDim = (int)vf.Sizes[0];
                int inDim = (int)qf.Sizes[1];
                var fusedTensor = new Tensor(AllocatorForWeight(qkvName), DType.Float32, qDim + kDim + vDim, inDim);
                using (var s0 = fusedTensor.Narrow(0, 0, qDim)) Ops.Copy(s0, qf);
                using (var s1 = fusedTensor.Narrow(0, qDim, kDim)) Ops.Copy(s1, kf);
                using (var s2 = fusedTensor.Narrow(0, qDim + kDim, vDim)) Ops.Copy(s2, vf);
                _weights[qkvName] = fusedTensor;
                _weights.Remove(qName); qf.Dispose();
                _weights.Remove(kName); kf.Dispose();
                _weights.Remove(vName); vf.Dispose();
                OnFusedProjectionCreated(qkvName, new[] { (qName, (long)qDim), (kName, (long)kDim), (vName, (long)vDim) });
                return true;
            }

            return false;
        }

        /// <summary>
        /// Called once for every fused projection a load creates (QKV via
        /// <see cref="TryFuseQkvWeights"/>, gate/up via <see cref="FuseGateUpWeights"/>),
        /// for both quantized and F32 results, after the fused weight is stored and its
        /// sources removed. <paramref name="members"/> lists each source weight name with
        /// its output-row count, in the fused row order. The base implementation records
        /// where each source's rows now live, which text LoRA reads to apply an adapter that
        /// names the sources (see <see cref="Lora.TextLoraBinding"/>); an override must call it.
        /// </summary>
        protected virtual void OnFusedProjectionCreated(string fusedName, IReadOnlyList<(string Member, long Rows)> members)
            => RecordFusedProjection(fusedName, members);

        /// <summary>
        /// Print the fusion copies this load declined, once, after all fusion has run.
        /// Silent when none were declined (the desktop default).
        /// </summary>
        private bool _reportedDeclinedFusion;

        protected void ReportDeclinedFusionCopies()
        {
            // Once per load, whichever fusion pass happens to run last for this family.
            if (_reportedDeclinedFusion || DeclinedFusionCopyCount <= 0)
                return;
            _reportedDeclinedFusion = true;
            Console.WriteLine(
                $"  Kept separate to save memory: {DeclinedFusionCopyCount} fusions, " +
                $"{DeclinedFusionCopyBytes / (1024.0 * 1024.0):0} MB of anonymous copies avoided " +
                "(TS_WEIGHT_FUSION_COPIES=1 to fuse anyway)");
        }

        protected bool HasMlxHostFallbackQuantizedWeights()
        {
            if (_backend != BackendType.Mlx)
                return false;

            foreach (var (name, weight) in _quantWeights)
            {
                if (!IsHostOnlyWeight(name) && !MlxQuantizedOps.CanPreloadQuantizedType(weight.GgmlType))
                    return true;
            }

            return false;
        }

        protected long MlxHostFallbackQuantizedBytes()
        {
            if (_backend != BackendType.Mlx)
                return 0;

            long bytes = 0;
            foreach (var (name, weight) in _quantWeights)
            {
                if (!IsHostOnlyWeight(name) && !MlxQuantizedOps.CanPreloadQuantizedType(weight.GgmlType))
                    bytes += weight.RawBytes;
            }

            return bytes;
        }

        protected long MlxNativePreloadableQuantizedBytes()
        {
            if (_backend != BackendType.Mlx)
                return 0;

            long bytes = 0;
            foreach (var (name, weight) in _quantWeights)
            {
                if (ShouldPreloadMlxQuantWeightToDevice(name, weight) && MlxQuantizedOps.CanPreloadQuantizedType(weight.GgmlType))
                    bytes += weight.RawBytes;
            }

            return bytes;
        }

        /// <param name="freshResult">The result was just allocated on a discrete GPU's GGML backend: its host bytes are written
        /// through the storage pointer without waiting for queued device work (an overlapped prompt step's,
        /// <see cref="IGraphExecutor.OverlapSteps"/>), which never writes a host buffer it did not download into.</param>
        protected unsafe void PopulateQuantizedRows(Tensor result, QuantizedWeight weight, int[] rowIndices, bool freshResult = false)
        {
            if (result == null)
                throw new ArgumentNullException(nameof(result));
            if (weight == null)
                throw new ArgumentNullException(nameof(weight));
            if (rowIndices == null)
                throw new ArgumentNullException(nameof(rowIndices));
            if (!weight.HasHostData)
                throw new InvalidOperationException("Quantized row lookup requires host-side weight data.");

            int dim = (int)weight.Ne0;
            if (result.DimensionCount != 2 || result.ElementType != DType.Float32 ||
                result.Sizes[0] != rowIndices.Length || result.Sizes[1] != dim)
            {
                throw new ArgumentException("Result tensor shape must be [rowIndices.Length, weight.Ne0].", nameof(result));
            }

            long rowBytes = NativeDequant.RowSize(weight.GgmlType, weight.Ne0);
            IntPtr basePtr = weight.Data;
            IntPtr dst = freshResult ? TensorComputePrimitives.GetStoragePointer(result) : (IntPtr)GetFloatPtr(result);
            // A prompt's rows in parallel (each row is its own dequant: the same values either way).
            if (rowIndices.Length >= 64)
                System.Threading.Tasks.Parallel.For(0, rowIndices.Length, Row);
            else
                for (int i = 0; i < rowIndices.Length; i++) Row(i);

            void Row(int i)
            {
                float* row = (float*)dst + (long)i * dim;
                NativeDequant.DequantizeToFloat32Native(weight.GgmlType, basePtr + (nint)((long)rowIndices[i] * rowBytes), (IntPtr)row, dim);
                weight.InverseBonsaiEmbeddingRow(new Span<float>(row, dim));
            }

            InvalidateTensorDeviceCache(result);
        }

        /// <summary>
        /// True when this model's FFN can run <c>ffn_gate</c> and <c>ffn_up</c> as
        /// two separate projections - i.e. when <see cref="FuseGateUpWeights"/> is
        /// allowed to leave a layer unfused.
        ///
        /// Default false, deliberately: most families look up
        /// <c>blk.N.ffn_gate_up.weight</c> unconditionally and would either throw
        /// or (worse) bind a null weight and produce silent garbage. Mixed-IQ "UD"
        /// GGUFs make that reachable, so a family that has not implemented the
        /// split path must say so at load time rather than fail later.
        /// </summary>
        /// <summary>Non-trivial per-tensor sidecar ".scale" tensors were found
        /// and attached to their QuantizedWeights at load time.</summary>
        protected bool HasSidecarWeightScales { get; private set; }

        /// <summary>
        /// llama.cpp-style NVFP4 sidecars: a 1-element F32 tensor named
        /// "&lt;base&gt;.scale" (converted from HF weight_scale_2) multiplies the
        /// matmul output of "&lt;base&gt;.weight". Attach the value to the weight so
        /// every consumer can apply it. ".input_scale" sidecars are calibration
        /// metadata that llama.cpp also ignores at inference. Vector-valued
        /// ".scale" tensors (per-expert / per-dim, e.g. Gemma4's) are left in
        /// _weights for their model-specific consumers.
        /// </summary>
        private void AttachSidecarWeightScales()
        {
            int attached = 0;
            foreach (var kv in _quantWeights)
            {
                if (!kv.Key.EndsWith(".weight", StringComparison.Ordinal))
                    continue;
                string scaleKey = kv.Key.Substring(0, kv.Key.Length - ".weight".Length) + ".scale";
                if (_weights.TryGetValue(scaleKey, out var st) && st.ElementCount() == 1)
                {
                    float v = st.GetElementsAsFloat(1)[0];
                    if (v != 1.0f)
                    {
                        kv.Value.Scale = v;
                        attached++;
                    }
                }
            }
            if (attached > 0)
            {
                HasSidecarWeightScales = true;
                Console.WriteLine($"  Per-tensor weight scales: {attached} sidecar .scale tensors attached (NVFP4 scale2)");
                if (IsTensorParallel && !SupportsTensorParallelWeightScales)
                    throw new NotSupportedException(
                        "This GGUF carries per-tensor weight-scale sidecars (.scale), which the " +
                        "tensor-parallel path for this architecture does not apply yet. " +
                        "Run it without --tp, or use a GGUF whose scales are folded into " +
                        "the quantized blocks.");
            }
        }

        /// <summary>
        /// Whether this architecture's tensor-parallel paths apply per-tensor
        /// sidecar weight scales (<see cref="QuantizedWeight.Scale"/>). The scalar
        /// itself is shard-invariant - it does not depend on the output row, and it
        /// distributes over the row-parallel AllReduce - so this is purely about
        /// whether every per-rank matmul in the family has been wired to apply it.
        /// </summary>
        protected virtual bool SupportsTensorParallelWeightScales => false;

        protected virtual bool SupportsSplitGateUpFfn => false;

        // On MLX a mixed-quant gate/up pair (IQ4_XS ffn_gate + Q5_K ffn_up in Qwen3.8
        // UD quants) stays two weights in their own formats instead of the gate being
        // requantized to Q5_K and fused. MLX runs Q5_K as 6-bit affine, so the fused
        // gate read 6 bits a weight where IQ4_XS reads 4.25, and the requantization
        // rounded the gate a second time. Qwen3.8-27B UD-Q4_K_XL on an M5 Pro, fused ->
        // split: decode 13.1 -> 13.9 tok/s, prefill 443 -> 432 (pp512) and 444 -> 454
        // (pp4096) tok/s, resident weights 17.9 -> 17.1 GB. Needs a family that can run
        // the pair as two matmuls (SupportsSplitGateUpFfn) and has a half-precision split
        // prefill FFN on MLX (SplitsMixedGateUpOnMlx; without one, prefill lost ~7%).
        protected virtual bool SplitsMixedGateUpOnMlx => false;

        private bool KeepMixedGateUpSplitOnMlx =>
            _backend == BackendType.Mlx && SupportsSplitGateUpFfn && SplitsMixedGateUpOnMlx;

        /// <summary>
        /// Whether a gate/up pair of these GGML types stays two weights (two products and a SwiGLU of two operands, which a
        /// family that <see cref="SupportsSplitGateUpFfn"/> runs on every path) instead of one fused ffn_gate_up. On ggml-cuda
        /// the two products and their SwiGLU are one kernel of ggml's own (MMQ or MMVQ with the GLU in its write-back), where a
        /// fused weight's product is followed by a separate SwiGLU pass over twice the rows; the products' K splits differ
        /// with the row count, so a family opts in per type where it measures faster. Default: fused.
        /// </summary>
        protected virtual bool KeepsGateUpApart(int gateType, int upType) => false;

        /// <summary>The pairs whose two products and GLU ggml-cuda runs as one kernel at least as fast as a fused weight's
        /// product and its GLU pass, in every family measured (LFM3, Muse-Glimmer, Gemma 4): Q8_0 and Q4_K of one type.</summary>
        protected bool GluJoinsProductsOnGgmlCuda(int gateType, int upType)
            => _backend == BackendType.GgmlCuda && gateType == upType && gateType is 8 /* Q8_0 */ or 12 /* Q4_K */;

        protected unsafe void FuseGateUpWeights(int numLayers = 0)
        {
            if (numLayers <= 0)
                numLayers = Config.NumLayers;
            int fused = 0;
            int requantized = 0;
            int keptApart = 0;
            // "layer:gateType+upType" - the type pair is the only place the
            // mismatch is ever surfaced, and it is what a future GGUF tripping a
            // DIFFERENT combination has to be diagnosed from.
            var splitLayers = new List<string>();
            var requantLayers = new List<string>();
            var keptMixedLayers = new List<string>();
            for (int l = 0; l < numLayers; l++)
            {
                string gateName = $"blk.{l}.ffn_gate.weight";
                string upName = $"blk.{l}.ffn_up.weight";
                string guName = $"blk.{l}.ffn_gate_up.weight";

                if (BonsaiHadamard != null && !BonsaiHadamard.CanFuseProjections(gateName, upName))
                    continue;

                if (_quantWeights.TryGetValue(gateName, out var gw) &&
                    _quantWeights.TryGetValue(upName, out var uw) &&
                    gw.Ne0 == uw.Ne0)
                {
                    if (SupportsSplitGateUpFfn && KeepsGateUpApart(gw.GgmlType, uw.GgmlType))
                    {
                        keptApart++;
                        continue;
                    }
                    // Mixed-quant "UD"/dynamic GGUFs (e.g. Qwen3.8 UD quants, where
                    // ffn_gate is IQ4_XS but ffn_up is Q5_K) store gate and up in
                    // different types, which a single fused tensor can't represent.
                    // Requantize the lower-fidelity side into the higher-fidelity
                    // type first, then fuse as usual.
                    if (gw.Scale != uw.Scale)
                    {
                        // Per-tensor sidecar scales differ: one fused tensor would
                        // need a single scalar for both halves. Keep the pair split;
                        // the split-FFN path applies each side's own scale.
                        splitLayers.Add($"{l}:scale {gw.Scale}!={uw.Scale}");
                        continue;
                    }

                    QuantizedWeight gateSrc = gw, upSrc = uw, requant = null;
                    if (gw.GgmlType != uw.GgmlType && KeepMixedGateUpSplitOnMlx)
                    {
                        keptMixedLayers.Add(
                            $"{l}:{(Runtime.GgmlTensorType)(uint)gw.GgmlType}+" +
                            $"{(Runtime.GgmlTensorType)(uint)uw.GgmlType}");
                        continue;
                    }
                    if (gw.GgmlType != uw.GgmlType)
                    {
                        requant = TryRequantizeForFusion(gw, uw, out bool requantIsGate);
                        if (requant == null)
                        {
                            // ggml refuses to quantize INTO IQ2_XXS / IQ2_XS /
                            // IQ1_S without an importance matrix
                            // (ggml_quantize_requires_imatrix), so a layer whose gate
                            // and up are both such types cannot be brought to a
                            // common type at load time. Collect and report ONCE below
                            // - ten per-layer WARNINGs read like ten problems - and
                            // let the report say whether this family can actually run
                            // the two projections separately (SupportsSplitGateUpFfn).
                            splitLayers.Add(
                                $"{l}:{(Runtime.GgmlTensorType)(uint)gw.GgmlType}+" +
                                $"{(Runtime.GgmlTensorType)(uint)uw.GgmlType}");
                            continue;
                        }
                        if (requantIsGate) gateSrc = requant; else upSrc = requant;
                        requantized++;
                        requantLayers.Add(
                            $"{l}:{(Runtime.GgmlTensorType)(uint)gw.GgmlType}+" +
                            $"{(Runtime.GgmlTensorType)(uint)uw.GgmlType}->" +
                            $"{(Runtime.GgmlTensorType)(uint)requant.GgmlType}");
                    }

                    // Where fusion IS possible it must produce a tensor at guName.
                    // (It is not always possible - see the split path above - and the
                    // FFN of every model that can load such a GGUF handles a missing
                    // guName by running gate and up separately.) If MLX view-fusion fails
                    // (gate/up not contiguous in the GGUF file), fall back to a
                    // copy. Cost is bounded — 2 tensors × per-layer, host memory
                    // released after the MLX device upload.
                    if (!TryCreateFusedQuantizedWeight(
                            SupportsSplitGateUpFfn, out QuantizedWeight fusedWeight, gateSrc, upSrc))
                    {
                        // Only reachable when the copy was declined for memory (see
                        // AllowWeightFusionCopies). Every family that reaches here runs
                        // gate and up as two matmuls when guName is absent, so drop the
                        // requantized temporary and leave the mapped sources in place.
                        if (requant != null)
                            requant.Dispose();
                        continue;
                    }

                    fusedWeight.Scale = gw.Scale;
                    var members = new[] { (gateName, gw.Ne1), (upName, uw.Ne1) };
                    _quantWeights[guName] = fusedWeight;
                    _quantWeights.Remove(gateName); gw.Dispose();
                    _quantWeights.Remove(upName); uw.Dispose();
                    if (requant != null && !ReferenceEquals(requant, fusedWeight))
                        requant.Dispose();
                    OnFusedProjectionCreated(guName, members);
                    fused++;
                }
                else if (_weights.TryGetValue(gateName, out var gf) &&
                         _weights.TryGetValue(upName, out var uf))
                {
                    int gateDim = (int)gf.Sizes[0], upDim = (int)uf.Sizes[0];
                    int inDim = (int)gf.Sizes[1];
                    var fusedTensor = new Tensor(AllocatorForWeight(guName), DType.Float32, gateDim + upDim, inDim);
                    using (var s0 = fusedTensor.Narrow(0, 0, gateDim)) Ops.Copy(s0, gf);
                    using (var s1 = fusedTensor.Narrow(0, gateDim, upDim)) Ops.Copy(s1, uf);
                    _weights[guName] = fusedTensor;
                    _weights.Remove(gateName); gf.Dispose();
                    _weights.Remove(upName); uf.Dispose();
                    OnFusedProjectionCreated(guName, new[] { (gateName, (long)gateDim), (upName, (long)upDim) });
                    fused++;
                }
            }
            if (fused > 0)
                Console.WriteLine(requantized > 0
                    ? $"  Fused projections: {fused} Gate+Up ({requantized} mixed-quant layers requantized to a common type)"
                    : $"  Fused projections: {fused} Gate+Up");
            if (keptApart > 0)
                Console.WriteLine($"  Gate and up kept apart: {keptApart} layers (the backend runs the two products and the SwiGLU as one kernel)");
            if (requantLayers.Count > 0)
            {
                // A dequantize+requantize of already-lossy weights is a real
                // (small) quality and VRAM change. It used to happen silently.
                Console.WriteLine(
                    $"    Requantized to fuse: {string.Join(", ", requantLayers)}");
            }
            if (splitLayers.Count > 0)
            {
                // ggml refuses to quantize INTO IQ2_XXS / IQ2_XS / IQ1_S without an
                // importance matrix, so a layer whose gate and up are BOTH such
                // types cannot be brought to a common type at load time.
                if (SupportsSplitGateUpFfn)
                {
                    Console.WriteLine(
                        $"  Split projections: {splitLayers.Count} of {numLayers} layers keep separate " +
                        "ffn_gate/ffn_up (mixed IQ quant types that would need an importance matrix to " +
                        "requantize). This model runs them as two matmuls instead of one, with identical " +
                        "output - no action needed.");
                }
                else
                {
                    Console.Error.WriteLine(
                        $"  WARNING: {splitLayers.Count} of {numLayers} layers have mixed-IQ ffn_gate/ffn_up that " +
                        "cannot be fused (requantizing into IQ2_XXS/IQ2_XS/IQ1_S needs an importance matrix), and " +
                        $"this architecture ({Config?.Architecture ?? "unknown"}) has no split-FFN path. Those layers " +
                        "have no usable FFN weight and generation will be wrong or will fail. Use a GGUF whose " +
                        "ffn_gate and ffn_up share a quant type - most non-UD quants do.");
                }
                Console.WriteLine($"    Layers: {string.Join(", ", splitLayers)}");
            }
            if (keptMixedLayers.Count > 0)
            {
                Console.WriteLine(
                    $"  Split projections: {keptMixedLayers.Count} of {numLayers} mixed-quant ffn_gate/ffn_up pairs run " +
                    "as two matmuls in their own types on MLX (no requantization).");
            }
            ReportDeclinedFusionCopies();
        }

        /// <summary>
        /// Produce a copy of the lower-fidelity side of a mixed-type gate/up pair,
        /// requantized to the other side's type so the pair can be fused. Prefers
        /// upcasting (smaller row size → larger); tries the opposite direction when
        /// the preferred target can't be produced without an importance matrix.
        /// Returns null when neither direction is possible.
        /// </summary>
        private unsafe QuantizedWeight TryRequantizeForFusion(QuantizedWeight gw, QuantizedWeight uw, out bool requantIsGate)
        {
            requantIsGate = false;
            if (!gw.HasHostData || !uw.HasHostData || gw.Ne0 != uw.Ne0)
                return null;

            long gRow = NativeDequant.RowSize(gw.GgmlType, gw.Ne0);
            long uRow = NativeDequant.RowSize(uw.GgmlType, uw.Ne0);
            QuantizedWeight lower = gRow <= uRow ? gw : uw;
            QuantizedWeight higher = gRow <= uRow ? uw : gw;

            QuantizedWeight result = TryRequantizeWeight(lower, higher.GgmlType);
            if (result != null)
            {
                requantIsGate = ReferenceEquals(lower, gw);
                return result;
            }

            result = TryRequantizeWeight(higher, lower.GgmlType);
            if (result != null)
            {
                requantIsGate = ReferenceEquals(higher, gw);
                return result;
            }

            return null;
        }

        /// <summary>
        /// Dequantize a weight row-chunk-wise to FP32 and requantize it into
        /// <paramref name="targetType"/>. Returns null when the conversion is not
        /// possible (imatrix-only target, or no native quantize available).
        /// </summary>
        private unsafe QuantizedWeight TryRequantizeWeight(QuantizedWeight src, int targetType)
        {
            try
            {
                long ne0 = src.Ne0, ne1 = src.Ne1;
                long srcRow = NativeDequant.RowSize(src.GgmlType, ne0);
                long dstRow = NativeDequant.RowSize(targetType, ne0);
                byte[] dstBuf = new byte[checked(dstRow * ne1)];
                const int ChunkRows = 512;
                int numChunks = (int)((ne1 + ChunkRows - 1) / ChunkRows);
                IntPtr srcBase = src.Data;
                bool failed = false;
                GCHandle hDst = GCHandle.Alloc(dstBuf, GCHandleType.Pinned);
                try
                {
                    IntPtr dstBase = hDst.AddrOfPinnedObject();
                    Parallel.For(0, numChunks,
                        () => new float[(long)ChunkRows * ne0],
                        (ci, state, f32) =>
                        {
                            if (Volatile.Read(ref failed))
                            {
                                state.Stop();
                                return f32;
                            }
                            long r = (long)ci * ChunkRows;
                            long rows = Math.Min(ChunkRows, ne1 - r);
                            fixed (float* pF32 = f32)
                            {
                                NativeDequant.DequantizeToFloat32Native(src.GgmlType,
                                    (IntPtr)((byte*)srcBase.ToPointer() + r * srcRow), (IntPtr)pF32, rows * ne0);
                                long written = GgmlGgufTensorDequant.QuantizeFloat32RowsOrZero(targetType,
                                    (IntPtr)pF32, (IntPtr)((byte*)dstBase.ToPointer() + r * dstRow), rows, ne0);
                                if (written != rows * dstRow)
                                {
                                    Volatile.Write(ref failed, true);
                                    state.Stop();
                                }
                            }
                            return f32;
                        },
                        _ => { });
                }
                finally
                {
                    hDst.Free();
                }

                if (failed)
                    return null;

                return new QuantizedWeight(dstBuf, targetType, ne0, ne1);
            }
            catch (Exception ex) when (IsRequantizeUnavailable(ex))
            {
                return null;
            }
        }

        private static bool IsRequantizeUnavailable(Exception ex)
        {
            if (ex is AggregateException agg)
                return agg.InnerExceptions.Count > 0 && agg.InnerExceptions.All(IsRequantizeUnavailable);
            return ex is DllNotFoundException or NotSupportedException;
        }

    }
}
