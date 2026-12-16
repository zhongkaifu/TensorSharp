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
/// (<see cref="Glm5NextRuntimeModel"/>) with the shared runtime's serving contract, except on the lanes
/// <see cref="GlmDsaArchitecture.LegacyHolds"/> keeps on the legacy <see cref="GlmDsaModel"/> until their gates close (section
/// 7.11, D80): there a load the legacy serves builds the legacy, and what only the runtime serves (tensor parallelism and host
/// experts on <c>--backend cuda</c>, the hybrid) builds the runtime. The legacy stays reachable otherwise only through the
/// oracle seam (<see cref="GlmDsaArchitecture.CreateLegacyModel"/>), which no host reaches.
/// </summary>
public sealed class Glm5NextDescriptorSwitchTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-switch-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>The held lanes, as section 7.11 records them. A lane leaves when the coordinator releases it (its gates
    /// closed): delete its row here and in <see cref="GlmDsaArchitecture.LegacyHolds"/> together. A lane is never added.</summary>
    private static readonly string[] HeldLanes = { "ggml_vulkan", "cuda (direct CUDA)", "ggml_cuda multi-node" };

    [Fact]
    public void TheHoldListIsTheRecordedOne()
    {
        foreach (GlmDsaArchitecture.LaneHold hold in GlmDsaArchitecture.LegacyHolds)
            output.WriteLine($"held: {hold.Lane} ({hold.OpenGates})");
        Assert.Equal(HeldLanes, GlmDsaArchitecture.LegacyHolds.Select(h => h.Lane).ToArray());
        Assert.All(GlmDsaArchitecture.LegacyHolds, h => Assert.False(string.IsNullOrWhiteSpace(h.OpenGates)));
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
        // The oracle's descriptor is the legacy contract and is not what the registry resolves.
        Assert.Equal(ServingImplementation.Bespoke, GlmDsaArchitecture.LegacyFlashDescriptor.Serving.Implementation);
        Assert.NotSame(GlmDsaArchitecture.LegacyFlashDescriptor, flash);
    }

    private static ModelCreateContext Context(BackendType backend, int tp = 1, int stages = 1, ITensorParallelGroup group = null)
        => new("glm5next.gguf", backend, probe: null, tpDegree: tp, tpGroup: group, layerSplitDegree: stages);

    /// <summary>Which model a load builds, lane by lane (the factory's decision, no weights read).</summary>
    [Theory]
    // Switched lanes: the runtime family whatever the placement.
    [InlineData(BackendType.Cpu, 1, 1, false)]
    [InlineData(BackendType.GgmlCpu, 1, 1, false)]
    [InlineData(BackendType.GgmlMetal, 1, 1, false)]
    [InlineData(BackendType.Mlx, 1, 1, false)]
    [InlineData(BackendType.GgmlCuda, 1, 1, false)]
    [InlineData(BackendType.GgmlCuda, 4, 1, false)]
    [InlineData(BackendType.GgmlCuda, 1, 4, false)]
    [InlineData(BackendType.GgmlCuda, 2, 2, false)]
    // ggml_vulkan: held wherever the legacy serves (one device, --tp, --layer-split); the hybrid has no legacy.
    [InlineData(BackendType.GgmlVulkan, 1, 1, true)]
    [InlineData(BackendType.GgmlVulkan, 4, 1, true)]
    [InlineData(BackendType.GgmlVulkan, 1, 4, true)]
    [InlineData(BackendType.GgmlVulkan, 2, 2, false)]
    // --backend cuda: held on one device and under --layer-split (the direct-CUDA engine's placements); --tp has no legacy.
    [InlineData(BackendType.Cuda, 1, 1, true)]
    [InlineData(BackendType.Cuda, 1, 4, true)]
    [InlineData(BackendType.Cuda, 4, 1, false)]
    [InlineData(BackendType.Cuda, 2, 2, false)]
    public void EachLaneBuildsItsModel(BackendType backend, int tp, int stages, bool legacy)
    {
        GlmDsaArchitecture.LaneHold hold = GlmDsaArchitecture.HoldFor(Context(backend, tp, stages));
        output.WriteLine($"{BackendNames.OptionName(backend)} tp {tp} x {stages} stage(s): {(hold == null ? "runtime" : "legacy, held: " + hold.Lane)}");
        Assert.Equal(legacy, hold != null);
    }

    /// <summary>Host experts: the legacy direct-CUDA engine keeps every expert in VRAM, so <c>--backend cuda --n-cpu-moe</c>
    /// builds the runtime; ggml_vulkan's legacy serves them and stays held.</summary>
    [Fact]
    public void HostExpertsOnAHeldLaneGoWhereTheyAreServed()
    {
        using (MoeCpuOffloadConfig.LayersForCurrentFlowInTests(4))
        {
            Assert.Null(GlmDsaArchitecture.HoldFor(Context(BackendType.Cuda)));
            Assert.Null(GlmDsaArchitecture.HoldFor(Context(BackendType.Cuda, stages: 4)));
            Assert.NotNull(GlmDsaArchitecture.HoldFor(Context(BackendType.GgmlVulkan)));
            Assert.NotNull(GlmDsaArchitecture.HoldFor(Context(BackendType.GgmlVulkan, tp: 4)));
            Assert.Null(GlmDsaArchitecture.HoldFor(Context(BackendType.GgmlCuda, tp: 4)));
        }
    }

    /// <summary>Multi-node placements on ggml_cuda (the legacy's native stages and ranks) are held until they are run on the
    /// runtime (D56); a local group of one node is not.</summary>
    [Fact]
    public void MultiNodePlacementsOnGgmlCudaAreHeld()
    {
        Assert.NotNull(GlmDsaArchitecture.HoldFor(Context(BackendType.GgmlCuda, tp: 2, group: new Group(2, nodes: 2))));
        Assert.Equal("ggml_cuda multi-node", GlmDsaArchitecture.HoldFor(Context(BackendType.GgmlCuda, tp: 2, group: new Group(2, nodes: 2))).Lane);
        Assert.NotNull(GlmDsaArchitecture.HoldFor(Context(BackendType.GgmlCuda, stages: 2, group: new Stages(2, nodes: 2))));
        Assert.Null(GlmDsaArchitecture.HoldFor(Context(BackendType.GgmlCuda, tp: 2, group: new Group(2, nodes: 1))));
    }

    /// <summary>Through the loader on the managed backend: the descriptor builds the runtime family; the oracle seam builds the
    /// legacy under its own contract.</summary>
    [Fact]
    public void TheLoaderBuildsTheRuntimeAndTheOracleSeamTheLegacy()
    {
        Directory.CreateDirectory(_dir);
        string path = Glm5NextGoldens.WriteFixture("g5n", _dir);
        using (ModelBase model = ModelBase.Create(path, BackendType.Cpu))
        {
            Assert.IsType<Glm5NextRuntimeModel>(model);
            Assert.Equal("glm5next", model.Config.Architecture);
        }
        using (ModelBase legacy = GlmDsaArchitecture.CreateLegacyModel(path, BackendType.Cpu))
            Assert.IsType<GlmDsaModel>(legacy);
        // The seam is for the next load only: the one after it resolves through the registry again.
        using (ModelBase again = ModelBase.Create(path, BackendType.Cpu))
            Assert.IsType<Glm5NextRuntimeModel>(again);
    }

    /// <summary>The pinned GGML backend's lane through the loader: the runtime family on ggml_cpu, ggml_metal and ggml_cuda,
    /// the legacy on the held ggml_vulkan.</summary>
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
        bool held = GlmDsaArchitecture.LegacyHolds.Any(h => h.Covers(Context(backend)));
        output.WriteLine($"{BackendNames.OptionName(backend)}: {model.GetType().Name}{(held ? " (held lane)" : "")}");
        if (held) Assert.IsType<GlmDsaModel>(model);
        else Assert.IsType<Glm5NextRuntimeModel>(model);
    }

    [MlxFact]
    public void MlxBuildsTheRuntimeFamily()
    {
        Directory.CreateDirectory(_dir);
        using ModelBase model = ModelBase.Create(Glm5NextGoldens.WriteFixture("g5n", _dir), BackendType.Mlx);
        Assert.IsType<Glm5NextRuntimeModel>(model);
    }

    /// <summary>The direct-CUDA lane is held: <c>--backend cuda</c> on one device builds the legacy engine.</summary>
    [CudaFact]
    public void TheHeldCudaLaneBuildsTheLegacyEngine()
    {
        Directory.CreateDirectory(_dir);
        string path = GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture(Path.Combine(_dir, "glm5next-cuda.gguf"));
        using ModelBase model = ModelBase.Create(path, BackendType.Cuda);
        Assert.IsType<GlmDsaModel>(model);
    }

    private sealed class Group(int degree, int nodes) : ITensorParallelGroup
    {
        public int Degree => degree;
        public int GlobalDegree => degree * nodes;
        public int GlobalRankOffset => 0;
        public int NodeCount => nodes;
        public int NodeId => 0;
        public bool IsActive => false;
        public IAllocator GetAllocator(int rank) => throw new NotSupportedException();
        public void AllReduce(Tensor[] tensors) => throw new NotSupportedException();
        public void Synchronize() => throw new NotSupportedException();
        public void Barrier() => throw new NotSupportedException();
        public void BroadcastControl(int op, int[] payload) => throw new NotSupportedException();
        public (int op, int[] payload) ReceiveControl() => throw new NotSupportedException();
        public void Send(float[] values, int count, int destination) => throw new NotSupportedException();
        public void Receive(float[] values, int count, int source) => throw new NotSupportedException();
        public void Dispose() { }
    }

    private sealed class Stages(int local, int nodes) : ILayerSplitGroup
    {
        public int Degree => local;
        public int GlobalDegree => local * nodes;
        public int GlobalRankOffset => 0;
        public int NodeCount => nodes;
        public int NodeId => 0;
        public bool IsActive => false;
        public IAllocator GetAllocator(int rank) => throw new NotSupportedException();
        public void AllReduce(Tensor[] tensors) => throw new NotSupportedException();
        public void Synchronize() => throw new NotSupportedException();
        public void Barrier() => throw new NotSupportedException();
        public void BroadcastControl(int op, int[] payload) => throw new NotSupportedException();
        public (int op, int[] payload) ReceiveControl() => throw new NotSupportedException();
        public void Send(float[] values, int count, int destination) => throw new NotSupportedException();
        public void Receive(float[] values, int count, int source) => throw new NotSupportedException();
        public void Dispose() { }
    }
}
