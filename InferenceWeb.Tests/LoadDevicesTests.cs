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

/// <summary>A load's devices opened beside the part of it that needs none (LoadDevices): which ones, each once a process, and
/// never an error of its own.</summary>
public sealed class LoadDevicesTests
{
    // Ordinals no machine of ours has, so that the process-wide set of opened devices never meets another test's.
    [Fact]
    public void APlacementsDevicesAreOpenedOnce()
    {
        var ranks = new ModelPlacementOptions { TpDegree = 2, TpDevices = "901,902", LayerSplitDevices = "903,904" };
        Assert.Equal(new[] { 901, 902 }, LoadDevices.DevicesToOpen(ranks));
        Assert.Empty(LoadDevices.DevicesToOpen(ranks));
        // Another load on one device they share and one of its own: only its own is new.
        Assert.Equal(new[] { 905 }, LoadDevices.DevicesToOpen(new ModelPlacementOptions { LayerSplitDegree = 2, LayerSplitDevices = "902,905" }));
        // A list the load will refuse names nothing to open here.
        Assert.Empty(LoadDevices.DevicesToOpen(new ModelPlacementOptions { TpDegree = 3, TpDevices = "906" }));
        Assert.Empty(LoadDevices.DevicesToOpen(new ModelPlacementOptions { TpDegree = 2, TpDevices = "907,x" }));
    }

    [Theory]
    [InlineData(BackendType.Cpu)]
    [InlineData(BackendType.GgmlCpu)]
    [InlineData(BackendType.GgmlMetal)]
    [InlineData(BackendType.GgmlVulkan)]
    [InlineData(BackendType.GgmlCuda)]
    public void OpeningNeverThrows(BackendType backend)
    {
        // On ggml_cuda the devices do not exist: the driver refuses them and nothing is said here.
        using (LoadDevices.OpenAhead(backend, new ModelPlacementOptions { LayerSplitDegree = 2, LayerSplitDevices = "911,912" })) { }
        using (LoadDevices.OpenAhead(backend, null)) { }
    }

    [CudaFact(GgmlBackend = BackendType.GgmlCuda)]
    public void ACudaDeviceOpensWithoutABackend()
    {
        Assert.Equal(1, GgmlBasicOps.OpenCudaContexts(new[] { 0 }));
        Assert.Equal(1, GgmlBasicOps.OpenCudaContexts(new[] { 990, 0 }));
        Assert.Equal(0, GgmlBasicOps.OpenCudaContexts(ReadOnlySpan<int>.Empty));
    }
}
