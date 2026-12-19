// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// A GGML context over several devices (tensor parallelism, a layer split, loopback ranks) keeps the native single-device
/// paths (fused kernels, the prompt conveyor, the device-copy shortcuts) off while it is live: from its init until its owner
/// retires it (<see cref="GgmlContext.ReleasePoolForDisposal"/>, or the disposal of its tensor-parallel group), not, as the
/// device count it left behind did, for the rest of the process. On a 4x A40 full lane that count turned the single-device
/// paths off for every test after the first multi-GPU one, and five tests failed or passed by the order the lane ran them in.
/// While ANY context over several devices is live they stay off: a second one made beside the first and retired (a
/// tensor-parallel test's speculative model beside its first) leaves the first's rank graphs without them.
/// The probes: a device copy read back through the one-device shortcut (DownloadDeviceCopyRanges), declined (-1) while a
/// context is live, and on ggml_cuda the shared BF16 activation cast of a wide prompt graph (a fused single-device path:
/// one node more), absent while a context is live.
/// </summary>
public sealed class GgmlMultiDeviceConfigurationTests
{
    [GgmlFact(BackendType.GgmlCuda, Devices = 2)]
    public void CudaSingleDevicePathsServeAgainOnceTheDevicesAreRetired() => Verify(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlVulkan, Devices = 2)]
    public void VulkanSingleDevicePathsServeAgainOnceTheDevicesAreRetired() => Verify(GgmlBackendType.Vulkan);

    /// <summary>Loopback ranks on ggml-cpu's one device are a multi-device context too: their group's disposal retires it and
    /// puts the thread back on rank 0.</summary>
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
            long fused = FusedNodes(backend);
            if (backend == GgmlBackendType.Cuda && CudaDevice.GetDevice(0).ComputeCapabilityMajor >= 8)
                Assert.Equal(1L, fused);   // the probe sees the fused path where it serves

            // A layer split's devices, retired by their owner.
            var stages = new GgmlContext([0, 1], backend, enableCollectives: false);
            try
            {
                Assert.NotEqual(0L, GgmlBasicOps.MultiDeviceConfiguration());
                Assert.Equal(-1, Read(key, bytes));
                Assert.Equal(0L, FusedNodes(backend));
            }
            finally { stages.ReleasePoolForDisposal(); }
            Assert.Equal(0L, GgmlBasicOps.MultiDeviceConfiguration());
            Assert.Equal(0, GgmlBasicOps.GetActiveRank());
            Assert.Equal(1, Read(key, bytes));
            Assert.Equal(fused, FusedNodes(backend));

            // Two at once, each retired while the other is live: the later one (a tensor-parallel group's, retired with the
            // group) first, as a second model made beside a live one is disposed first, then the earlier. The paths stay off
            // until both are retired.
            var earlier = new GgmlContext([0, 1], backend, enableCollectives: false);
            var ranks = new GgmlContext([0, 1], backend);
            var group = new GgmlTensorParallelGroup(ranks);
            try
            {
                group.Dispose();
                ranks.ReleasePoolForDisposal();
                Assert.NotEqual(0L, GgmlBasicOps.MultiDeviceConfiguration());
                Assert.Equal(-1, Read(key, bytes));
                Assert.Equal(0L, FusedNodes(backend));
            }
            finally
            {
                group.Dispose();
                ranks.ReleasePoolForDisposal();
                earlier.ReleasePoolForDisposal();
            }
            Assert.Equal(0L, GgmlBasicOps.MultiDeviceConfiguration());
            Assert.Equal(1, Read(key, bytes));
            Assert.Equal(fused, FusedNodes(backend));

            // And retired in the order they were made.
            var first = new GgmlContext([0, 1], backend, enableCollectives: false);
            var second = new GgmlContext([0, 1], backend, enableCollectives: false);
            try
            {
                first.ReleasePoolForDisposal();
                Assert.NotEqual(0L, GgmlBasicOps.MultiDeviceConfiguration());
                Assert.Equal(-1, Read(key, bytes));
            }
            finally
            {
                first.ReleasePoolForDisposal();
                second.ReleasePoolForDisposal();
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

    /// <summary>On ggml_cuda, the nodes the shared BF16 activation cast adds to a 256-row graph of two BF16 projections of one
    /// input (<see cref="GgmlCudaSharedPrefillBf16Tests"/>): 1 on a one-device context of a CC 8.0+ GPU, 0 while a context over
    /// several devices is live. 0 elsewhere.</summary>
    private static unsafe long FusedNodes(GgmlBackendType backend)
    {
        if (backend != GgmlBackendType.Cuda) return 0;
        const int rows = 256, inner = 256, width = 256;
        var random = new Random(176);
        var inputs = new float[inner * rows];
        var a = new ushort[inner * width];
        var b = new ushort[inner * width];
        for (int i = 0; i < inputs.Length; ++i) inputs[i] = random.NextSingle() - 0.5f;
        for (int i = 0; i < a.Length; ++i)
        {
            a[i] = (ushort)(BitConverter.SingleToUInt32Bits(random.NextSingle() - 0.5f) >> 16);
            b[i] = (ushort)(BitConverter.SingleToUInt32Bits(random.NextSingle() - 0.5f) >> 16);
        }
        using var environment = new NativeEnvScope();
        environment.Set("GGML_CUDA_CUBLAS_COMPUTE_TYPE", null);
        fixed (float* x = inputs)
        fixed (ushort* wa = a, wb = b)
        {
            try
            {
                environment.Set("TS_GGML_CUDA_SHARE_PREFILL_BF16_CAST", "0");
                long baseline = GgmlCudaSharedPrefillBf16Tests.Run((nint)x, (nint)wa, (nint)wb, rows, inner, width).Nodes;
                environment.Set("TS_GGML_CUDA_SHARE_PREFILL_BF16_CAST", "1");
                long added = GgmlCudaSharedPrefillBf16Tests.Run((nint)x, (nint)wa, (nint)wb, rows, inner, width).Nodes - baseline;
                Assert.True(added == 0 || CudaDevice.GetDevice(0).ComputeCapabilityMajor >= 8, $"{added} cast nodes on a pre-Ampere GPU");
                return added;
            }
            finally
            {
                GgmlBasicOps.InvalidateHostBuffer((nint)wa);
                GgmlBasicOps.InvalidateHostBuffer((nint)wb);
            }
        }
    }
}
