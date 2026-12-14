// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp.Models;
using TensorSharp.Runtime;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// The shared predicate that sizes a step's work to its devices' room (StandardDecoderModel.BoundsReplayGraphsByDeviceRoom): it
/// holds when every device of the step reports its room, one device being the mesh of one. Which devices report is a property
/// of the executor (StandardDecoderModel.DeviceReportsRoom), so the predicate needs no reading of a device; the sizing's own
/// numbers are the stand-in tests' (PromptStepsPastTheDevicesRoomRunInRoundsThatFit, DecodeStepsShortOfRoomGiveThePromptArenaBack,
/// TheGraphCacheIsBoundedByTheDevicesRoomWithADrafter and the DeviceRoom tests).
/// </summary>
public class DeviceRoomPredicateTests
{
    /// <summary>One ggml_cuda device reports its room, as the gate it replaces held for it alone, one ggml_vulkan device (its
    /// VRAM heap's budget) and one ggml_metal device (its working set capped by what macOS can give without compressing); a
    /// mesh's ggml_cuda, ggml_vulkan and direct-CUDA devices each report theirs; no other executor does (a direct-CUDA device
    /// alone accounts its memory itself: StandardDecoderModel.DeviceRoomManaged).</summary>
    [Fact]
    public void DiscreteAndMetalDevicesAndMeshDevicesReportTheirRoom()
    {
        foreach (BackendType backend in new[] { BackendType.GgmlCuda, BackendType.GgmlVulkan, BackendType.GgmlMetal })
            Assert.True(StandardDecoderModel.DeviceReportsRoom(backend, singleDevice: true, 0, 0), $"one {backend} device");
        foreach (BackendType backend in new[] { BackendType.GgmlCuda, BackendType.GgmlVulkan, BackendType.Cuda })
            for (int rank = 0; rank < 2; rank++)
                Assert.True(StandardDecoderModel.DeviceReportsRoom(backend, singleDevice: false, rank, rank), $"{backend} mesh device {rank}");
        foreach (BackendType backend in new[] { BackendType.GgmlMetal, BackendType.Mlx, BackendType.Cpu, BackendType.GgmlCpu })
            Assert.False(StandardDecoderModel.DeviceReportsRoom(backend, singleDevice: false, 0, 1), $"{backend} mesh device");
        foreach (BackendType backend in new[] { BackendType.Cpu, BackendType.GgmlCpu, BackendType.Mlx, BackendType.Cuda })
            Assert.False(StandardDecoderModel.DeviceReportsRoom(backend, singleDevice: true, 0, 0), $"one {backend} device");
    }
}
