// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.IO;
using System.Linq;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Stage S10 of docs/design/glm53flash-unified.md: the <c>glm5next</c> descriptor builds the shared runtime's family
/// (<see cref="Glm5NextRuntimeModel"/>) with the shared runtime's serving contract on every lane. The legacy model, its hold
/// list and its oracle seam were deleted at stage S11; glm-dsa keeps its own model and contract.
/// </summary>
public sealed class Glm5NextDescriptorSwitchTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-switch-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    [Fact]
    public void TheDescriptorDeclaresTheSharedRuntimesContract()
    {
        Assert.True(ModelArchitectureRegistry.TryGet("glm5next", out var flash));
        Assert.True(ModelArchitectureRegistry.TryGet("glm5-next", out var alias));
        Assert.Same(flash, alias);
        Assert.Same(GlmDsaArchitecture.FlashDescriptor, flash);
        Assert.Equal(ServingImplementation.SharedRuntime, flash.Serving.Implementation);
        Assert.Empty(flash.Serving.Gaps());
        Assert.Contains(BackendType.Mlx, flash.Serving.Backends);
        // glm-dsa keeps the legacy model and its own contract.
        Assert.True(ModelArchitectureRegistry.TryGet("glm-dsa", out var older));
        Assert.Equal(ServingImplementation.Bespoke, older.Serving.Implementation);
        Assert.DoesNotContain("glm5next", older.Aliases);
        // Multi-node layer split and tensor parallelism stay declared on ggml_cuda.
        Assert.True(flash.SupportsDistributedLayerSplit);
        Assert.Equal(new[] { BackendType.GgmlCuda }, flash.DistributedLayerSplitBackends);
        Assert.True(flash.SupportsDistributedTensorParallel);
        Assert.Equal(new[] { BackendType.GgmlCuda }, flash.DistributedTensorParallelBackends);
    }

    /// <summary>Through the loader on the managed backend: the descriptor builds the runtime family.</summary>
    [Fact]
    public void TheLoaderBuildsTheRuntimeOnTheManagedBackend()
    {
        Directory.CreateDirectory(_dir);
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        using ModelBase model = ModelBase.Create(path, BackendType.Cpu);
        Assert.IsType<Glm5NextRuntimeModel>(model);
        Assert.Equal("glm5next", model.Config.Architecture);
    }

    /// <summary>The pinned GGML backend's lane through the loader: the runtime family on ggml_cpu, ggml_metal, ggml_cuda and
    /// ggml_vulkan.</summary>
    [Fact]
    public void ThePinnedGgmlLaneBuildsItsModel()
    {
        if (TestGates.GgmlPinSkip(TestGates.PinnedGgmlBackend) is { } skip)
        {
            output.WriteLine($"not run: {skip}");
            return;
        }
        BackendType backend = TestGates.PinnedGgmlBackend;
        Directory.CreateDirectory(_dir);
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        using ModelBase model = ModelBase.Create(path, backend);
        output.WriteLine($"{BackendNames.OptionName(backend)}: {model.GetType().Name}");
        Assert.IsType<Glm5NextRuntimeModel>(model);
    }

    [MlxFact]
    public void MlxBuildsTheRuntimeFamily()
    {
        Directory.CreateDirectory(_dir);
        using ModelBase model = ModelBase.Create(Glm5NextGoldens.WriteFixture("g5n", _dir), BackendType.Mlx);
        Assert.IsType<Glm5NextRuntimeModel>(model);
    }

    /// <summary><c>--backend cuda</c> builds the runtime family (the CUDA graph executor).</summary>
    [CudaFact]
    public void TheCudaLaneBuildsTheRuntimeFamily()
    {
        Directory.CreateDirectory(_dir);
        string path = GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture(Path.Combine(_dir, "glm5next-cuda.gguf"));
        using ModelBase model = ModelBase.Create(path, BackendType.Cuda);
        Assert.IsType<Glm5NextRuntimeModel>(model);
    }
}
