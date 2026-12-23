// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp.GGML;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The device room a discrete GGML device reports (TSGgml_DeviceMemoryInfo; the runtime sizes slots and prompt steps by it):
/// ggml_cuda's cudaMemGetInfo, and on ggml_vulkan the VRAM heap's VK_EXT_memory_budget reading TensorSharp asks the driver for
/// itself (ggml_ops_vulkan_memory.cpp: ggml-vulkan's own report re-enumerated the devices at every query, 0.22 ms on an A40,
/// and counted the 256 MB BAR heap as room). The reading follows the device memory this process allocates, and a mesh's rank
/// is asked without moving the calling thread's rank (TSGgml_DeviceMemoryInfoOfRank).
/// </summary>
public sealed class GgmlDeviceMemoryInfoTests
{
    private readonly ITestOutputHelper _output;

    public GgmlDeviceMemoryInfoTests(ITestOutputHelper output) => _output = output;

    [GgmlFact(BackendType.GgmlVulkan)]
    public void VulkanRoomFollowsTheDevicesAllocations() => RoomFollowsAllocations(GgmlBackendType.Vulkan);

    [GgmlFact(BackendType.GgmlCuda)]
    public void CudaRoomFollowsTheDevicesAllocations() => RoomFollowsAllocations(GgmlBackendType.Cuda);

    /// <summary>The second device reads its own memory. Two MIG instances of one GPU share its PCI bus id, by which the reading
    /// had found the first one for both.</summary>
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void TheSecondCudaDevicesRoomFollowsItsOwnAllocations()
    {
        try
        {
            RoomFollowsAllocations(GgmlBackendType.Cuda, device: 1);
        }
        finally
        {
            _ = new GgmlContext([0], GgmlBackendType.Cuda);   // the later tests' device
        }
    }

    private void RoomFollowsAllocations(GgmlBackendType type, int device = 0)
    {
        const long MiB = 1L << 20, Bytes = 1L << 30;
        // Other work on the device (another process) moves the reading between two queries; a GiB is far past it.
        const long Slack = 96 * MiB;
        _ = new GgmlContext([device], type);
        Assert.True(GgmlBasicOps.TryGetDeviceMemoryInfo(out long free0, out long total), $"{type}: no device memory reading");
        Assert.True(total > 0 && free0 >= 0 && free0 <= total, $"{type}: free {free0 / MiB} MiB of {total / MiB} MiB");
        Assert.True(GgmlBasicOps.TryGetDeviceMemoryInfo(0, out long rankFree, out long rankTotal), $"{type}: rank 0 gave no reading");
        Assert.Equal(total, rankTotal);
        Assert.True(Math.Abs(rankFree - free0) <= Slack, $"{type}: rank 0 reads {rankFree / MiB} MiB free, the active device {free0 / MiB}");
        Assert.False(GgmlBasicOps.TryGetDeviceMemoryInfo(15, out _, out _), $"{type}: a rank with no backend gave a reading");
        if (free0 < 2 * Bytes)
        {
            _output.WriteLine($"{type}: {free0 / MiB} MiB free, too little to allocate {Bytes / MiB} MiB beside other work");
            return;
        }

        IntPtr host = GgmlBasicOps.AlignedAlloc(Bytes);
        Assert.NotEqual(IntPtr.Zero, host);
        try
        {
            // The copy is made on one device only, which this context is: an earlier mesh test in the run retired its devices
            // (its device count had refused the copy for the rest of the process).
            Assert.True(GgmlBasicOps.EnsureDeviceCopyFromHost(host, Bytes), $"{type}: no device copy made in a one-device context");
            Assert.True(GgmlBasicOps.TryGetDeviceMemoryInfo(out long free1, out _));
            GgmlBasicOps.InvalidateHostBuffer(host);
            Assert.True(GgmlBasicOps.TryGetDeviceMemoryInfo(out long free2, out _));
            _output.WriteLine($"{type}: {total / MiB} MiB total; free {free0 / MiB} MiB, {free1 / MiB} MiB with a {Bytes / MiB} MiB copy, "
                + $"{free2 / MiB} MiB after it went");
            Assert.True(Math.Abs(free0 - free1 - Bytes) <= Slack,
                $"{type}: a {Bytes / MiB} MiB copy took {(free0 - free1) / MiB} MiB of the reading");
            Assert.True(Math.Abs(free2 - free0) <= Slack, $"{type}: {free2 / MiB} MiB free after the copy went, {free0 / MiB} before");
        }
        finally
        {
            GgmlBasicOps.InvalidateHostBuffer(host);
            GgmlBasicOps.AlignedFree(host);
        }
    }
}
