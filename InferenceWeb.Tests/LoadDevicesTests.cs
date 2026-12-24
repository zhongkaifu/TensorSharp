// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>A load's device opened beside the part of it that needs none (LoadDevices): for a load on the first device only, once
/// a process, and never an error of its own.</summary>
public sealed class LoadDevicesTests
{
    [Fact]
    public void OnlyALoadOnTheFirstDeviceOpensItAhead()
    {
        Assert.True(LoadDevices.UsesTheFirstDevice(new ModelPlacementOptions()));
        Assert.False(LoadDevices.UsesTheFirstDevice(new ModelPlacementOptions { TpDegree = 2 }));
        Assert.False(LoadDevices.UsesTheFirstDevice(new ModelPlacementOptions { LayerSplitDegree = 2 }));
        Assert.False(LoadDevices.UsesTheFirstDevice(new ModelPlacementOptions { TpDevices = "1" }));
        Assert.False(LoadDevices.UsesTheFirstDevice(new ModelPlacementOptions { LayerSplitDevices = "1" }));
        Assert.False(LoadDevices.UsesTheFirstDevice(new ModelPlacementOptions { DistributedNodeId = "0", DistributedPeers = "127.0.0.1:9" }));
    }

    [Theory]
    [InlineData(BackendType.Cpu)]
    [InlineData(BackendType.GgmlCpu)]
    [InlineData(BackendType.GgmlMetal)]
    [InlineData(BackendType.GgmlVulkan)]
    [InlineData(BackendType.GgmlCuda)]
    public void OpeningNeverThrows(BackendType backend)
    {
        // On ggml_cuda without a device the driver refuses, and nothing is said here.
        using (LoadDevices.OpenAhead(backend, new ModelPlacementOptions { TpDegree = 2, TpDevices = "911,912" })) { }
        using (LoadDevices.OpenAhead(backend, new ModelPlacementOptions())) { }
    }

    /// <summary>A load asks for a device that is being opened already: it waits for that opening.</summary>
    [Fact]
    public void ALaterLoadWaitsForAnOpeningUnderWay()
    {
        IDisposable first = LoadDevices.OpenAhead(BackendType.GgmlCuda, new ModelPlacementOptions());
        using (LoadDevices.OpenAhead(BackendType.GgmlCuda, new ModelPlacementOptions())) { }
        Assert.True(LoadDevices.OpeningIsOver);
        first.Dispose();
    }

    [CudaFact(GgmlBackend = BackendType.GgmlCuda)]
    public void ACudaDeviceOpensWithoutABackend()
    {
        Assert.Equal(1, GgmlBasicOps.OpenCudaContexts(new[] { 0 }));
        Assert.Equal(1, GgmlBasicOps.OpenCudaContexts(new[] { 990, 0 }));
        Assert.Equal(0, GgmlBasicOps.OpenCudaContexts(ReadOnlySpan<int>.Empty));
    }
}
