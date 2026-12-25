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
/// spans several, under the key a graph binds; a weight no file holds as it is goes in the same batch from its host bytes; a
/// weight already resident is not written again; and a failed read leaves no device copy behind (nothing unwritten is ever
/// published).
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
    public void GgmlCudaDevicesTakeHostHeldWeightsWithTheFilesOnes() => HostHeldWeightsWithTheFilesOnes(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void GgmlVulkanDevicesTakeHostHeldWeightsWithTheFilesOnes() => HostHeldWeightsWithTheFilesOnes(GgmlBackendType.Vulkan);

    /// <summary>
    /// One batch of a weight no file holds (a fused projection's host copy: 72 MiB, so two jobs of several staging slices, with a
    /// tail that is no whole slice), a file's weight and a small host-held one: each device copy holds its own source's bytes.
    /// The host buffers are overwritten after the upload, so what is read back over them can only be the device's.
    /// </summary>
    private void HostHeldWeightsWithTheFilesOnes(GgmlBackendType device)
    {
        byte[] held = Floats((18L << 20) + 12345, 11), file = Floats((3L << 20) + 77, 12), small = Floats(500, 13);
        long[] at = WriteFile(Header, file);
        byte[][] expected = { held, file, small };
        var host = new IntPtr[3];
        GgmlGraphExecutor executor = GgmlGraphExecutor.For(device);
        try
        {
            for (int i = 0; i < host.Length; i++)
            {
                host[i] = Marshal.AllocHGlobal(expected[i].Length);
                Marshal.Copy(i == 1 ? Floats(file.Length / 4, 14) : expected[i], 0, host[i], expected[i].Length);
            }
            var weights = new List<GgmlWeightFile>
            {
                new(host[0], host[0], held.Length, F32, held.Length / 4, 1, 1, 0, -1, 0),
                new(host[1], host[1], file.Length, F32, file.Length / 4, 1, 1, 0, 0, at[0]),
                new(host[2], host[2], small.Length, F32, small.Length / 4, 1, 1, 0, -1, 0),
            };
            GgmlWeightFilesResult result = GgmlWeightFiles.Upload(weights, new[] { _path }, 4, 0, "weight-files-test");
            Assert.Equal(new[] { true, true, true }, result.Resident);
            Assert.Equal(3, result.Uploaded);
            Assert.Equal((long)held.Length + file.Length + small.Length, result.Bytes);
            for (int i = 0; i < host.Length; i++)
            {
                Marshal.Copy(Floats(expected[i].Length / 4, 20 + i), 0, host[i], expected[i].Length);
                Assert.True(expected[i].AsSpan().SequenceEqual(DownloadGgml(host[i], expected[i].Length)), $"weight {i}'s device copy holds other bytes");
            }
        }
        finally
        {
            foreach (IntPtr buffer in host)
                if (buffer != IntPtr.Zero)
                {
                    executor.Invalidate(buffer);
                    Marshal.FreeHGlobal(buffer);
                }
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

    /// <summary>
    /// Pieced weights (GgmlWeightFile.Pieced): two ranks' slices of a stacked weight [64 x 8 rows, 3 experts] in the file are
    /// assembled on the device straight from it, each rank's output rows of every expert (contiguous pieces) and each rank's input
    /// columns of every row (row strips), every rank's pieces of one expert served by one read; a plain file weight and a
    /// host-sourced weight go in the same call. Each device copy holds exactly the bytes the host cut gives (the host buffers hold
    /// others and are never read); a pieced weight whose pieces leave a byte uncovered is refused and leaves no device copy.
    /// </summary>
    [CudaFact(GgmlBackend = BackendType.GgmlCuda)]
    public void GgmlCudaDevicesAssembleRankSlicesFromFilePieces() => RankSlicesFromFilePieces(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void GgmlVulkanDevicesAssembleRankSlicesFromFilePieces() => RankSlicesFromFilePieces(GgmlBackendType.Vulkan);

    private void RankSlicesFromFilePieces(GgmlBackendType backend)
    {
        const int Experts = 3, Rows = 8, Cols = 64, Ranks = 2;
        const long RowBytes = Cols * 4, PerExpert = Rows * RowBytes;
        byte[] stack = Floats(Experts * Rows * Cols, 11), plain = Floats(4096, 12), hosted = Floats(2048, 13);
        long[] at = WriteFile(Header, plain, stack);
        // The host cuts: rank r's output rows [r*4, r*4+4) of every expert, and its input columns [r*32, r*32+32) of every row.
        byte[] OutputRows(int r)
        {
            var b = new byte[Experts * (Rows / Ranks) * RowBytes];
            for (int e = 0; e < Experts; e++)
                Array.Copy(stack, e * PerExpert + r * (Rows / Ranks) * RowBytes, b, e * (Rows / Ranks) * RowBytes, (Rows / Ranks) * RowBytes);
            return b;
        }
        byte[] InputColumns(int r)
        {
            long strip = RowBytes / Ranks;
            var b = new byte[Experts * Rows * strip];
            for (int e = 0; e < Experts; e++)
                for (int j = 0; j < Rows; j++)
                    Array.Copy(stack, e * PerExpert + j * RowBytes + r * strip, b, (e * Rows + j) * strip, strip);
            return b;
        }
        var expected = new List<byte[]> { OutputRows(0), OutputRows(1), InputColumns(0), InputColumns(1), plain, hosted };
        var hosts = new List<IntPtr>();
        GgmlGraphExecutor executor = GgmlGraphExecutor.For(backend);
        try
        {
            for (int i = 0; i < expected.Count; i++)
            {
                IntPtr h = Marshal.AllocHGlobal(expected[i].Length);
                Marshal.Copy(i == 5 ? hosted : Floats(expected[i].Length / 4, 20 + i), 0, h, expected[i].Length);
                hosts.Add(h);
            }
            GgmlWeightFile Pieced(int i, long ne0, long ne1) => new(hosts[i], hosts[i], expected[i].Length, F32, ne0, ne1, 1, 0, GgmlWeightFile.Pieced, 0);
            var weights = new List<GgmlWeightFile>
            {
                Pieced(0, Cols, Experts * Rows / Ranks), Pieced(1, Cols, Experts * Rows / Ranks),
                Pieced(2, Cols / Ranks, Experts * Rows), Pieced(3, Cols / Ranks, Experts * Rows),
                new(hosts[4], hosts[4], plain.Length, F32, plain.Length / 4, 1, 1, 0, 0, at[0]),
                new(hosts[5], hosts[5], hosted.Length, F32, hosted.Length / 4, 1, 1, 0, -1, 0),
            };
            var pieces = new List<GgmlWeightFilePiece>();
            for (int e = 0; e < Experts; e++)
                for (int r = 0; r < Ranks; r++)
                {
                    long expert = at[1] + e * PerExpert, rows = (Rows / Ranks) * RowBytes, strip = RowBytes / Ranks;
                    pieces.Add(new GgmlWeightFilePiece(r, 0, expert + r * rows, e * rows, rows, 0, 0, Group: e));
                    pieces.Add(new GgmlWeightFilePiece(2 + r, 0, expert + r * strip, e * Rows * strip, Rows * strip, RowBytes, strip, Group: e));
                }
            GgmlWeightFilesResult done = GgmlWeightFiles.Upload(weights, pieces, new[] { _path }, 4, 0, "weight-file-pieces-test");
            Assert.Equal(new[] { true, true, true, true, true, true }, done.Resident);
            Assert.Equal(6, done.Uploaded);
            for (int i = 0; i < expected.Count; i++)
                Assert.True(expected[i].AsSpan().SequenceEqual(GgmlBasicOps.ReadRankDeviceCopy(0, hosts[i], expected[i].Length)),
                    $"weight {i}'s device copy is not the bytes its host cut gives");
            foreach (IntPtr h in hosts) executor.Invalidate(h);

            // A rank's pieces that leave its last row strip uncovered: refused before anything is written, no copy left behind.
            var short_ = pieces.FindAll(p => !(p.Item == 3 && p.Group == Experts - 1));
            var error = Assert.Throws<InvalidOperationException>(() =>
                GgmlWeightFiles.Upload(weights, short_, new[] { _path }, 4, 0, "weight-file-pieces-test"));
            Assert.Contains("pieces hold", error.Message);
            for (int i = 0; i < expected.Count; i++)
                Assert.False(GgmlBasicOps.HasResidentDeviceCopy(hosts[i], expected[i].Length), $"the refused upload left weight {i}'s device copy");
        }
        finally
        {
            foreach (IntPtr h in hosts)
            {
                executor.Invalidate(h);
                Marshal.FreeHGlobal(h);
            }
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
