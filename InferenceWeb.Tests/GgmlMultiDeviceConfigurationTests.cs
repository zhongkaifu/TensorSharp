// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// A GGML context over several devices (tensor parallelism, a layer split, loopback ranks) keeps the native single-device
/// paths (fused kernels, the prompt conveyor, the device-copy shortcuts) off while it is live: from its init until its owner
/// retires it (<see cref="GgmlContext.ReleasePoolForDisposal"/>, or the disposal of its tensor-parallel group), not, as the
/// device count it left behind did, for the rest of the process. On a 4x A40 full lane that count turned the single-device
/// paths off for every test after the first multi-GPU one, and five tests failed or passed by the order the lane ran them in.
/// The probe is a device copy read back through the one-device shortcut (DownloadDeviceCopyRanges), declined (-1) while a
/// configuration is live; a later init replaces the configuration, so retiring the context before it changes nothing.
/// </summary>
public sealed class GgmlMultiDeviceConfigurationTests
{
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void CudaSingleDevicePathsServeAgainOnceTheDevicesAreRetired() => Verify(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlVulkan, Devices = 2)]
    public void VulkanSingleDevicePathsServeAgainOnceTheDevicesAreRetired() => Verify(GgmlBackendType.Vulkan);

    /// <summary>Loopback ranks on ggml-cpu's one device are a configuration too: their group's disposal retires it and puts
    /// the thread back on rank 0.</summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public void LoopbackRanksAreRetiredWithTheirGroup()
    {
        var group = new GgmlTensorParallelGroup(GgmlContext.CreateLoopback(GgmlBackendType.Cpu, 2));
        try
        {
            Assert.NotEqual(0L, GgmlBasicOps.MultiDeviceConfiguration());
            GgmlBasicOps.SetActiveRank(1);
        }
        finally { group.Dispose(); }
        Assert.Equal(0L, GgmlBasicOps.MultiDeviceConfiguration());
        Assert.Equal(0, GgmlBasicOps.GetActiveRank());
    }

    private static void Verify(GgmlBackendType backend)
    {
        _ = new GgmlAllocator(new GgmlContext([0], backend), 0);
        const long bytes = 256;
        IntPtr key = Marshal.AllocHGlobal((IntPtr)bytes);
        try
        {
            Assert.Equal(0L, GgmlBasicOps.MultiDeviceConfiguration());
            Assert.True(GgmlBasicOps.ZeroDeviceCopies([key], [bytes]));
            Assert.Equal(1, Read(key, bytes));

            // A layer split's devices, retired by their owner.
            var stages = new GgmlContext([0, 1], backend, enableCollectives: false);
            long first = GgmlBasicOps.MultiDeviceConfiguration();
            try
            {
                Assert.NotEqual(0L, first);
                Assert.Equal(-1, Read(key, bytes));
            }
            finally { stages.ReleasePoolForDisposal(); }
            Assert.Equal(0L, GgmlBasicOps.MultiDeviceConfiguration());
            Assert.Equal(0, GgmlBasicOps.GetActiveRank());
            Assert.Equal(1, Read(key, bytes));

            // A tensor-parallel group's, retired with the group; an earlier context's release leaves a later one live.
            var earlier = new GgmlContext([0, 1], backend, enableCollectives: false);
            var ranks = new GgmlContext([0, 1], backend);
            var group = new GgmlTensorParallelGroup(ranks);
            try
            {
                long live = GgmlBasicOps.MultiDeviceConfiguration();
                Assert.NotEqual(0L, live);
                Assert.NotEqual(first, live);
                earlier.ReleasePoolForDisposal();
                Assert.Equal(live, GgmlBasicOps.MultiDeviceConfiguration());
                Assert.Equal(-1, Read(key, bytes));
            }
            finally
            {
                group.Dispose();
                earlier.ReleasePoolForDisposal();
                ranks.ReleasePoolForDisposal();
            }
            Assert.Equal(0L, GgmlBasicOps.MultiDeviceConfiguration());
            Assert.Equal(1, Read(key, bytes));
        }
        finally
        {
            GgmlBasicOps.InvalidateHostBuffer(key);
            Marshal.FreeHGlobal(key);
        }
    }

    private static int Read(IntPtr key, long bytes)
    {
        var values = new byte[bytes];
        var pin = GCHandle.Alloc(values, GCHandleType.Pinned);
        try
        {
            int copied = GgmlBasicOps.DownloadDeviceCopyRanges(key, pin.AddrOfPinnedObject(), [0L], [0L], [bytes]);
            if (copied == 1) Assert.All(values, value => Assert.Equal(0, value));
            return copied;
        }
        finally { pin.Free(); }
    }
}
