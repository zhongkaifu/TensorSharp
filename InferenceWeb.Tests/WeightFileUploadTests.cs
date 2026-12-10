// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.Cuda.Interop;
using TensorSharp.GGML;
using TensorSharp.Models;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// The load's file uploads (GgmlWeightFiles on the discrete GGML devices, CudaQuantizedOps.PreloadQuantizedWeightsFromFiles on
/// direct CUDA) write a weight's device copy from its range of the model file, by contiguous per-thread 64 MiB jobs, never
/// from the mapping: the device must hold the FILE's bytes (the host buffer here holds others), every job of a weight that
/// spans several, under the key a graph binds; a weight already resident is not written again; and a failed read leaves no
/// device copy behind (nothing unwritten is ever published).
/// </summary>
public sealed class WeightFileUploadTests : IDisposable
{
    private const int F32 = 0;                       // GGML_TYPE_F32
    private const int Q8_0 = 8;                      // GGML_TYPE_Q8_0: 34 bytes a block of 32
    private const long Header = 4096 + 136;          // the weights start at an unaligned file offset
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"ts-weight-files-{Guid.NewGuid():N}.bin");

    public void Dispose()
    {
        try { File.Delete(_path); } catch (IOException) { }
    }

    /// <summary>A file of <paramref name="header"/> bytes of noise, then each of <paramref name="weights"/>; returns their offsets.</summary>
    private long[] WriteFile(long header, params byte[][] weights)
    {
        var rng = new Random(7);
        var offsets = new long[weights.Length];
        using var f = new FileStream(_path, FileMode.Create, FileAccess.Write);
        var noise = new byte[header];
        rng.NextBytes(noise);
        f.Write(noise);
        for (int i = 0; i < weights.Length; i++)
        {
            offsets[i] = f.Position;
            f.Write(weights[i]);
        }
        return offsets;
    }

    private static byte[] Bytes(long count, int seed)
    {
        var b = new byte[count];
        new Random(seed).NextBytes(b);
        return b;
    }

    /// <summary>F32 values whose bytes are all finite floats (a device copy compared by value must not hold NaNs).</summary>
    private static byte[] Floats(long count, int seed)
    {
        var rng = new Random(seed);
        var v = new float[count];
        for (long i = 0; i < count; i++) v[i] = (float)(rng.NextDouble() * 2 - 1);
        return MemoryMarshal.AsBytes(v.AsSpan()).ToArray();
    }

    /// <summary>The device copy of host bytes <paramref name="host"/> (keyed by them), read back over them: the cache's own
    /// device-to-host sync (DownloadDeviceCopyRanges is single-device only, and the test process may hold a split's devices).</summary>
    private static byte[] DownloadGgml(IntPtr host, long length)
    {
        GgmlBasicOps.SyncHostBuffer(host, length);
        var values = new byte[length];
        Marshal.Copy(host, values, 0, checked((int)length));
        return values;
    }

    [CudaFact(GgmlBackend = BackendType.GgmlCuda)]
    public void GgmlDevicesHoldTheFileBytesUnderTheBoundKey()
    {
        // A 72 MiB weight (two 64 MiB jobs) and a small one behind it; host buffers of other bytes, the second keyed apart
        // from its host bytes (a quantized weight's cache key). The first's device copy is read back over its host buffer.
        byte[] big = Floats(18L << 20, 1), small = Floats(64 * 1024, 2);
        long[] at = WriteFile(Header, big, small);
        IntPtr hostBig = Marshal.AllocHGlobal(big.Length), hostSmall = Marshal.AllocHGlobal(small.Length);
        var keyHolder = new object();
        GCHandle keyHandle = GCHandle.Alloc(keyHolder);
        IntPtr key = GCHandle.ToIntPtr(keyHandle);
        GgmlGraphExecutor executor = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
        try
        {
            Marshal.Copy(Floats(big.Length / 4, 3), 0, hostBig, big.Length);
            Marshal.Copy(Floats(small.Length / 4, 4), 0, hostSmall, small.Length);
            var weights = new List<GgmlWeightFile>
            {
                new(hostBig, hostBig, big.Length, F32, big.Length / 4, 1, 1, 0, 0, at[0]),
                new(key, hostSmall, small.Length, F32, small.Length / 4, 1, 1, 0, 0, at[1]),
            };
            GgmlWeightFilesResult first = GgmlWeightFiles.Upload(weights, new[] { _path }, 4, 0, "weight-files-test");
            Assert.Equal(new[] { true, true }, first.Resident);
            Assert.Equal(2, first.Uploaded);
            Assert.Equal(big.Length + small.Length, first.Bytes);
            Assert.Equal(big, DownloadGgml(hostBig, big.Length));
            // The second is found under its key (its bytes come by the same jobs as the first's).
            Assert.True(GgmlBasicOps.HasResidentDeviceCopy(key, small.Length));

            GgmlWeightFilesResult again = GgmlWeightFiles.Upload(weights, new[] { _path }, 4, 0, "weight-files-test");
            Assert.Equal(new[] { true, true }, again.Resident);
            Assert.Equal(0, again.Uploaded);
        }
        finally
        {
            executor.Invalidate(hostBig);
            executor.Invalidate(key);
            keyHandle.Free();
            Marshal.FreeHGlobal(hostBig);
            Marshal.FreeHGlobal(hostSmall);
        }
    }

    [CudaFact(GgmlBackend = BackendType.GgmlCuda)]
    public void AFailedGgmlReadLeavesNoDeviceCopy()
    {
        byte[] weight = Floats(256 * 1024, 5);
        long[] at = WriteFile(Header, weight);
        IntPtr host = Marshal.AllocHGlobal(weight.Length);
        GgmlGraphExecutor executor = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
        try
        {
            // The range runs past the end of the file: the read fails after the copy was bound.
            var weights = new List<GgmlWeightFile> { new(host, host, weight.Length, F32, weight.Length / 4, 1, 1, 0, 0, at[0] + 4096) };
            var error = Assert.Throws<InvalidOperationException>(() =>
                GgmlWeightFiles.Upload(weights, new[] { _path }, 2, 0, "weight-files-test"));
            Assert.Contains("EOF", error.Message);
            Assert.False(GgmlBasicOps.HasResidentDeviceCopy(host, weight.Length), "the failed upload left a device copy it never wrote");
        }
        finally
        {
            executor.Invalidate(host);
            Marshal.FreeHGlobal(host);
        }
    }

    [CudaFact]
    public void DirectCudaDevicesHoldTheFileBytes()
    {
        // Q8_0 rows of 4096: 64 MiB jobs join the adjacent weights and cut the large one.
        const long width = 4096, rowBytes = width / 32 * 34;
        byte[] big = Bytes(rowBytes * 18000, 11), a = Bytes(rowBytes * 3, 12), b = Bytes(rowBytes * 5, 13);
        long[] at = WriteFile(Header, a, big, b);
        using var allocator = new CudaAllocator();
        IntPtr[] keys = { (IntPtr)0x5a5a0001, (IntPtr)0x5a5a0002, (IntPtr)0x5a5a0003 };
        byte[][] data = { a, big, b };
        try
        {
            var weights = new List<CudaFileWeight>();
            for (int i = 0; i < 3; i++)
                weights.Add(new CudaFileWeight(allocator, keys[i], Q8_0, width, data[i].Length / rowBytes, data[i].Length, _path, at[i]));
            long written = CudaQuantizedOps.PreloadQuantizedWeightsFromFiles(weights, 4, dropPageCache: false, "weight-files-test");
            Assert.Equal(a.Length + big.Length + b.Length, written);
            for (int i = 0; i < 3; i++)
            {
                Assert.True(CudaQuantizedOps.TryGetResidentDevicePtr(allocator, keys[i], out IntPtr device, out int type));
                Assert.Equal(Q8_0, type);
                var back = new byte[data[i].Length];
                var pin = GCHandle.Alloc(back, GCHandleType.Pinned);
                try
                {
                    allocator.Context.MakeCurrent();
                    CudaDriverApi.cuMemcpyDtoH(pin.AddrOfPinnedObject(), device, new UIntPtr((ulong)back.Length)).ThrowOnError();
                }
                finally { pin.Free(); }
                Assert.Equal(data[i], back);
            }
            Assert.Equal(0, CudaQuantizedOps.PreloadQuantizedWeightsFromFiles(weights, 4, dropPageCache: false, "weight-files-test"));

            // A range past the end of the file fails, and publishes nothing.
            IntPtr late = (IntPtr)0x5a5a0004;
            Assert.ThrowsAny<IOException>(() => CudaQuantizedOps.PreloadQuantizedWeightsFromFiles(
                new[] { new CudaFileWeight(allocator, late, Q8_0, width, 3, a.Length, _path, at[2] + b.Length - rowBytes) }, 2, false, "weight-files-test"));
            Assert.False(CudaQuantizedOps.TryGetResidentDevicePtr(allocator, late, out _, out _));
        }
        finally
        {
            CudaQuantizedOps.ClearDeviceCache(allocator);
        }
    }

    /// <summary>The runtime's load sends the routed experts with the other weights in one batch, and only those of the layers
    /// the device runs: a layer whose experts run on the host (here <c>--n-cpu-moe 2</c>; the plan's own host layers take the
    /// same test, IsExpertLayerOffloaded) keeps no device copy of them, every other layer holds its stacks before any step
    /// ran.</summary>
    [CudaFact(GgmlBackend = BackendType.GgmlCuda)]
    public void TheLoadUploadsOnlyTheExpertsItsDevicesRun()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"ts-weight-files-moe-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        MoeCpuOffloadConfig.SetLayers(2);
        try
        {
            string path = new Qwen35MoeSyntheticModelBuilder { Layers = 4, UniformWeightType = SyntheticGguf.GgmlType.BF16 }
                .Write(Path.Combine(dir, "q35-moe.gguf"));
            using var model = new Qwen35RuntimeModel(path, BackendType.GgmlCuda);
            for (int layer = 0; layer < 4; layer++)
            {
                var stacks = model.LayerExpertStacksForTests(layer);
                Assert.NotEmpty(stacks);
                foreach ((IntPtr data, long bytes) in stacks)
                    Assert.Equal(layer >= 2, GgmlBasicOps.HasResidentDeviceCopy(data, bytes));
            }
        }
        finally
        {
            MoeCpuOffloadConfig.Reset();
            try { Directory.Delete(dir, true); } catch (IOException) { }
        }
    }
}
