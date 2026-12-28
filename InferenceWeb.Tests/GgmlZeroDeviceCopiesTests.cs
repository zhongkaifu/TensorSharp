// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;

namespace InferenceWeb.Tests;

/// <summary>
/// Device copies primed together (<see cref="GgmlBasicOps.ZeroDeviceCopies"/>) are slices of one shared device buffer: each
/// reads back as zeros, a range written into one lands in that slice only, the per-key paths (range uploads and downloads,
/// a device-side zero fill) address each slice at its offset, and every key releases its copy on its own. Only backends that
/// keep separate device copies (CUDA, Vulkan) place them; elsewhere the call primes nothing.
/// </summary>
public sealed class GgmlZeroDeviceCopiesTests
{
    [GgmlFact(BackendType.GgmlCuda)]
    public void CudaSlicesOfASharedBufferBehaveAsSeparateCopies() => Verify(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void VulkanSlicesOfASharedBufferBehaveAsSeparateCopies() => Verify(GgmlBackendType.Vulkan);

    [GgmlFact(BackendType.GgmlCuda)]
    public void ResidentStateCopiesValidateTheEntireBatchBeforeWriting()
    {
        var allocator = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Cuda), 0);
        using var source = new Tensor(allocator, DType.Float32, 16);
        using var target = new Tensor(allocator, DType.Float32, 16);
        using var absent = new Tensor(allocator, DType.Float32, 16);
        const int bytes = 16 * sizeof(float);
        IntPtr sourceKey = TensorComputePrimitives.GetStoragePointer(source);
        IntPtr targetKey = TensorComputePrimitives.GetStoragePointer(target);
        IntPtr absentKey = TensorComputePrimitives.GetStoragePointer(absent);
        IHostStateGraphExecutor executor = GgmlGraphExecutor.For(GgmlBackendType.Cuda);

        Assert.True(GgmlBasicOps.ZeroDeviceCopies([sourceKey, targetKey], [bytes, bytes]));
        for (int i = 0; i < bytes; i++) Marshal.WriteByte(sourceKey, i, (byte)(i + 1));
        GgmlBasicOps.UploadHostBufferRanges(sourceKey, [0L], [bytes]);
        var copy = new ResidentF32StateCopy(source, target, 4, 8, 8, 3, 16, 12);
        Assert.False(executor.TryCopyResidentF32State([copy, copy with { Target = absent }]));
        Assert.Equal(0L, GgmlBasicOps.CachedBufferBytes(absentKey));
        Assert.False(executor.TryCopyResidentF32State([copy, copy with { TargetOffset = 12 }]));
        GgmlBasicOps.SyncHostBufferRanges(targetKey, [0L], [bytes]);
        AssertBytes(targetKey, bytes, _ => 0, "a declined batch changed the first destination");

        Fill(targetKey, bytes, 0xAA);
        Assert.True(executor.TryCopyResidentF32State([copy]));
        AssertBytes(targetKey, bytes, _ => 0xAA, "the copy changed host memory before synchronization");
        GgmlBasicOps.SyncHostBufferRanges(targetKey, [0L], [bytes]);
        AssertBytes(targetKey, bytes, i => i switch
        {
            >= 8 and < 16 => (byte)(i - 3),
            >= 20 and < 28 => (byte)(i + 1),
            >= 32 and < 40 => (byte)(i + 5),
            _ => 0,
        }, "the strided device copy changed the wrong bytes");
    }

    /// <summary>A download of 4 MiB and more has several threads fault its host pages in first (Linux): each range takes the
    /// device's bytes, and the bytes between and around the ranges, some on the same pages, stay as they were.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void CudaDownloadsLeaveTheBytesAroundTheirRangesAlone() => VerifyLargeDownload(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void VulkanDownloadsLeaveTheBytesAroundTheirRangesAlone() => VerifyLargeDownload(GgmlBackendType.Vulkan);

    private static unsafe void VerifyLargeDownload(GgmlBackendType backend)
    {
        _ = new GgmlAllocator(new GgmlContext([0], backend), 0);
        const int bytes = 12 << 20, around = 8192, total = bytes + 2 * around, start = around + 64;   // on no page boundary
        long[] offsets = { 0, (3 << 20) + 1000, (9 << 20) + 1 }, lengths = { (3 << 20) + 7, 5 << 20, (2 << 20) + 4095 };
        byte* block = (byte*)NativeMemory.AlignedAlloc(total, 4096);
        var key = (IntPtr)(block + start);
        static byte Pattern(int i) => (byte)(i * 31 + (i >> 12) + 1);
        try
        {
            for (int i = 0; i < total; i++) block[i] = Pattern(i);
            Assert.True(GgmlBasicOps.ZeroDeviceCopies([key], [bytes]));
            GgmlBasicOps.SyncHostBufferRanges(key, offsets, lengths);
            int kept = 0, taken = 0;
            for (int i = 0; i < total; i++)
            {
                long o = i - start;
                bool inside = false;
                for (int r = 0; r < offsets.Length; r++) inside |= o >= offsets[r] && o < offsets[r] + lengths[r];
                if (inside && block[i] != 0) taken++;
                if (!inside && block[i] != Pattern(i)) kept++;
            }
            Assert.Equal((0, 0), (taken, kept));
        }
        finally
        {
            GgmlBasicOps.InvalidateHostBuffer(key);
            NativeMemory.AlignedFree(block);
        }
    }

    private static void Verify(GgmlBackendType backend)
    {
        _ = new GgmlAllocator(new GgmlContext([0], backend), 0);
        long[] sizes = { 4096, 1000, 65536 + 12, 4 };
        var keys = new IntPtr[sizes.Length];
        try
        {
            for (int i = 0; i < keys.Length; i++)
            {
                keys[i] = Marshal.AllocHGlobal((IntPtr)sizes[i]);
                Fill(keys[i], sizes[i], 0xAB);
            }

            Assert.True(GgmlBasicOps.ZeroDeviceCopies(keys, sizes));
            for (int i = 0; i < keys.Length; i++)
            {
                Assert.Equal(sizes[i], GgmlBasicOps.CachedBufferBytes(keys[i]));
                GgmlBasicOps.SyncHostBufferRanges(keys[i], new[] { 0L }, new[] { sizes[i] });
                AssertBytes(keys[i], sizes[i], _ => 0, $"key {i} after priming");
            }

            // A range of key 1 uploaded to its slice, and key 2's whole bytes to its own: neither reaches the other.
            for (int b = 0; b < 300; b++) Marshal.WriteByte(keys[1], 100 + b, (byte)(b + 1));
            GgmlBasicOps.UploadHostBufferRanges(keys[1], new[] { 100L }, new[] { 300L });
            Fill(keys[2], sizes[2], 0x5A);
            GgmlBasicOps.UploadHostBufferRanges(keys[2], new[] { 0L }, new[] { sizes[2] });
            for (int i = 0; i < keys.Length; i++) Fill(keys[i], sizes[i], 0xEE);
            for (int i = 0; i < keys.Length; i++) GgmlBasicOps.SyncHostBufferRanges(keys[i], new[] { 0L }, new[] { sizes[i] });
            AssertBytes(keys[0], sizes[0], _ => 0, "key 0 beside an upload");
            AssertBytes(keys[1], sizes[1], o => o is >= 100 and < 400 ? (byte)(o - 99) : (byte)0, "key 1's uploaded range");
            AssertBytes(keys[2], sizes[2], _ => 0x5A, "key 2's upload");
            AssertBytes(keys[3], sizes[3], _ => 0, "key 3 beside an upload");

            // The per-key device-side zero fill of key 1 (already primed: a slice) clears that slice only. That path serves
            // whenever no context over several devices is live: a tensor-parallel test before this one retired its devices
            // (it had refused the fill for the rest of the process once any test had set up several devices).
            Assert.True(PerKeyFillServed(), "the per-key device-side zero fill was refused in a one-device context");
            Assert.True(GgmlBasicOps.ZeroDeviceCopies(new[] { keys[1] }, new[] { sizes[1] }));
            for (int i = 0; i < keys.Length; i++) Fill(keys[i], sizes[i], 0xEE);
            GgmlBasicOps.SyncHostBufferRanges(keys[1], new[] { 0L }, new[] { sizes[1] });
            GgmlBasicOps.SyncHostBufferRanges(keys[2], new[] { 0L }, new[] { sizes[2] });
            AssertBytes(keys[1], sizes[1], _ => 0, "key 1 zero-filled again");
            AssertBytes(keys[2], sizes[2], _ => 0x5A, "key 2 beside a zero fill");
            VerifyZeroingWhereTheCopiesLive(keys, sizes);

            // Released one at a time, the other slices stay readable until their own release.
            GgmlBasicOps.InvalidateHostBuffer(keys[0]);
            Assert.Equal(0, GgmlBasicOps.CachedBufferBytes(keys[0]));
            Fill(keys[2], sizes[2], 0xEE);
            GgmlBasicOps.SyncHostBufferRanges(keys[2], new[] { 0L }, new[] { sizes[2] });
            AssertBytes(keys[2], sizes[2], _ => 0x5A, "key 2 after key 0's release");
        }
        finally
        {
            foreach (IntPtr key in keys)
            {
                if (key == IntPtr.Zero) continue;
                GgmlBasicOps.InvalidateHostBuffer(key);
                Assert.Equal(0, GgmlBasicOps.CachedBufferBytes(key));
                Marshal.FreeHGlobal(key);
            }
        }
    }

    /// <summary>The copies that keys have, zeroed on the device (<see cref="GgmlBasicOps.TryZeroExistingDeviceCopies"/>): only those
    /// named and only the bytes named, neighbours as one range, a key without a copy left without one, and nothing at all where a
    /// key names more than its copy holds. The host's bytes stay as they are.</summary>
    private static void VerifyZeroingWhereTheCopiesLive(IntPtr[] keys, long[] sizes)
    {
        void Upload(int i, byte value)
        {
            Fill(keys[i], sizes[i], value);
            GgmlBasicOps.UploadHostBufferRanges(keys[i], [0L], [sizes[i]]);
        }
        void Holds(int i, Func<long, byte> expected, string what)
        {
            Fill(keys[i], sizes[i], 0xEE);
            GgmlBasicOps.SyncHostBufferRanges(keys[i], [0L], [sizes[i]]);
            AssertBytes(keys[i], sizes[i], expected, $"{what}: key {i}");
        }

        Upload(0, 0xC7);
        Assert.False(GgmlBasicOps.TryZeroExistingDeviceCopies([keys[0], keys[2]], [sizes[0], sizes[2] + 1], out _));
        Holds(0, _ => 0xC7, "a key that names more than its copy holds");

        IntPtr absent = Marshal.AllocHGlobal(4);
        try
        {
            Upload(1, 0x31);
            Upload(3, 0x6E);
            Assert.True(GgmlBasicOps.TryZeroExistingDeviceCopies([keys[3], absent, keys[0]], [sizes[3], 4L, sizes[0]], out int apart));
            Assert.Equal(2, apart);
            Assert.Equal(0, GgmlBasicOps.CachedBufferBytes(absent));
            AssertBytes(keys[3], sizes[3], _ => 0x6E, "clearing a device copy does not rewrite the host");
            Holds(0, _ => 0, "named");
            Holds(1, _ => 0x31, "between those named");
            Holds(2, _ => 0x5A, "between those named");
            Holds(3, _ => 0, "named");
        }
        finally
        {
            GgmlBasicOps.InvalidateHostBuffer(absent);
            Marshal.FreeHGlobal(absent);
        }

        for (int i = 0; i < keys.Length; i++) Upload(i, (byte)(0x41 + i));
        Assert.True(GgmlBasicOps.TryZeroExistingDeviceCopies([keys[2], keys[0], keys[3], keys[1]], [sizes[2], sizes[0], sizes[3], sizes[1]], out int beside));
        Assert.Equal(1, beside);
        for (int i = 0; i < keys.Length; i++) Holds(i, _ => 0, "beside each other");

        for (int i = 0; i < keys.Length; i++) Upload(i, (byte)(0x51 + i));
        Assert.True(GgmlBasicOps.TryZeroExistingDeviceCopies([keys[0], keys[1], keys[2]], [sizes[0], 400L, sizes[2]], out int parted));
        Assert.Equal(2, parted);
        Holds(0, _ => 0, "a part of the next copy");
        Holds(1, o => o < 400 ? (byte)0 : (byte)0x52, "a part of a copy");
        Holds(2, _ => 0, "behind a part of a copy");
        Holds(3, _ => 0x54, "not named");

        Upload(2, 0x5A);
    }

    private static bool PerKeyFillServed()
    {
        IntPtr probe = Marshal.AllocHGlobal(64);
        try { return GgmlBasicOps.ZeroDeviceCopy(probe, 64); }
        finally
        {
            GgmlBasicOps.InvalidateHostBuffer(probe);
            Marshal.FreeHGlobal(probe);
        }
    }

    private static void Fill(IntPtr p, long bytes, byte value)
    {
        for (long o = 0; o < bytes; o++) Marshal.WriteByte(p, (int)o, value);
    }

    private static void AssertBytes(IntPtr p, long bytes, Func<long, byte> expected, string what)
    {
        for (long o = 0; o < bytes; o++)
        {
            byte got = Marshal.ReadByte(p, (int)o);
            if (got != expected(o))
                Assert.Fail($"{what}: byte {o} is 0x{got:X2}, expected 0x{expected(o):X2}");
        }
    }
}
