// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Models.Backends;

namespace InferenceWeb.Tests;

/// <summary>
/// D05: a model's backend resources (allocator, device group, native context) come from its backend's provider as a
/// reference-counted <see cref="BackendSession"/>; models can share one, and only the last owner retires it.
/// </summary>
public sealed class BackendSessionTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-backend-session-" + Guid.NewGuid().ToString("N"));
    private readonly string _model;

    public BackendSessionTests()
    {
        Directory.CreateDirectory(_dir);
        _model = new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 2 }.Write(Path.Combine(_dir, "m.gguf"));
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static float[] Logits(ModelBase model)
    {
        model.ResetKVCache();
        return (float[])model.Forward(new[] { 1, 2, 3, 4 }).Clone();
    }

    public static TheoryData<BackendType> Backends => new() { BackendType.Cpu, TestGates.PinnedGgmlBackend };

    [Theory]
    [MemberData(nameof(Backends))]
    public void AModelMakesItsOwnSessionAndRetiresIt(BackendType backend)
    {
        ModelBase model = ModelBase.Create(_model, backend, ModelPlacementOptions.Default);
        BackendSession session = model.BackendSession;
        Assert.Equal(backend, session.Backend);
        Assert.Equal(1, session.References);
        Assert.Same(session.Allocator, model.DirectAllocatorForTelemetry);
        model.Dispose();
        Assert.True(session.IsRetired);
    }

    [Theory]
    [MemberData(nameof(Backends))]
    public void ModelsShareASessionAndTheLastOwnerRetiresIt(BackendType backend)
    {
        float[] alone;
        using (ModelBase solo = ModelBase.Create(_model, backend, ModelPlacementOptions.Default))
            alone = Logits(solo);

        BackendSession session = BackendSessions.Create(BackendSessionRequest.Single(backend));
        ModelBase first = ModelBase.Create(_model, session);
        ModelBase second = ModelBase.Create(_model, session);
        Assert.Same(session, first.BackendSession);
        Assert.Same(session, second.BackendSession);
        Assert.Same(first.DirectAllocatorForTelemetry, second.DirectAllocatorForTelemetry);
        Assert.Equal(3, session.References);   // the caller's and the two models'

        Assert.Equal(alone, Logits(first));
        first.Dispose();
        Assert.False(session.IsRetired);   // the second model still runs on it
        Assert.Equal(alone, Logits(second));
        second.Dispose();
        Assert.False(session.IsRetired);   // the caller's reference
        session.Release();
        Assert.True(session.IsRetired);
        Assert.Throws<ObjectDisposedException>(() => ModelBase.Create(_model, session));
    }

    [Fact]
    public void AModelCreatedOnASessionRunsOnTheSessionsBackend()
    {
        BackendSession session = BackendSessions.Create(BackendSessionRequest.Single(BackendType.Cpu));
        try
        {
            ModelBase model = ModelBase.Create(_model, session);
            Assert.Equal(BackendType.Cpu, model.BackendSession.Backend);
            model.Dispose();
        }
        finally { session.Release(); }
        Assert.True(session.IsRetired);
    }

    private sealed class CountingProvider(IBackendSessionProvider inner) : IBackendSessionProvider
    {
        public int Sessions;
        public BackendSession Create(BackendSessionRequest request)
        {
            Sessions++;
            return inner.Create(request);
        }

        public IAllocator CreateStageAllocator(BackendSession session, StageAllocatorRequest stage)
            => inner.CreateStageAllocator(session, stage);
    }

    /// <summary>A host "device" a provider makes for a stage that must be disposed (as a direct-CUDA stage allocator is).</summary>
    private sealed class DisposableHostDevice(Action? onDispose = null) : CpuAllocator(BlasEnum.DotNet), IDisposable
    {
        public int Disposals;
        public void Dispose()
        {
            Disposals++;
            onDispose?.Invoke();
        }
    }

    /// <summary>The built-in CPU provider, recording the stage allocators it is asked for and making later stages disposable
    /// devices the session owns.</summary>
    private sealed class StagingProvider(IBackendSessionProvider inner) : IBackendSessionProvider
    {
        public readonly List<(BackendSession Session, int Rank, int Degree)> Stages = new();
        public BackendSession Create(BackendSessionRequest request) => inner.Create(request);

        public IAllocator CreateStageAllocator(BackendSession session, StageAllocatorRequest stage)
        {
            Stages.Add((session, stage.Rank, stage.Degree));
            return stage.Rank == 0 ? inner.CreateStageAllocator(session, stage) : session.Own(new DisposableHostDevice());
        }
    }

    /// <summary>A model that places its own blocks over whole-layer stages, as the diffusion families do
    /// (<c>StageDeviceAllocators</c>).</summary>
    private sealed class StageProbeModel : ModelBase
    {
        public StageProbeModel(int stages) : base("stage-probe.gguf", BackendType.Cpu, layerSplitDegree: stages, openGguf: false)
            => Config = new ModelConfig { Architecture = "probe", VocabSize = 8, NumLayers = 1 };

        public IReadOnlyList<IAllocator> Stages() => StageDeviceAllocators();
        protected override float[] ForwardCore(int[] tokens) => throw new NotSupportedException();
        protected override void ResetKVCacheCore() { }
    }

    /// <summary>D05: a model's whole-layer stage allocators come from its session's provider (asked once a stage), rank 0 is
    /// the session's own allocator, and what the provider made for a later stage the session owns: it outlives nothing but the
    /// session, which disposes it once when its last owner retires it.</summary>
    [Fact]
    public void StageAllocatorsComeFromTheProviderAndRetireWithTheSession()
    {
        IBackendSessionProvider builtIn = BackendSessions.ProviderFor(BackendType.Cpu);
        var staging = new StagingProvider(builtIn);
        BackendSessions.Register(BackendType.Cpu, staging);
        try
        {
            var model = new StageProbeModel(2);
            BackendSession session = model.BackendSession;
            IReadOnlyList<IAllocator> stages = model.Stages();
            Assert.Equal(2, stages.Count);
            Assert.Same(session.Allocator, stages[0]);
            var device = Assert.IsType<DisposableHostDevice>(stages[1]);
            Assert.Equal(new[] { (session, 0, 2), (session, 1, 2) }, staging.Stages);
            Assert.Same(stages, model.Stages());   // made once a model
            Assert.Equal(2, staging.Stages.Count);
            Assert.Equal(1, session.OwnedResources);
            Assert.Equal(0, device.Disposals);

            model.Dispose();
            Assert.True(session.IsRetired);
            Assert.Equal(1, device.Disposals);
            Assert.Equal(0, session.OwnedResources);
            session.Release();   // nothing left to retire
            Assert.Equal(1, device.Disposals);
        }
        finally
        {
            BackendSessions.Register(BackendType.Cpu, builtIn);
        }
    }

    /// <summary>What a session owns it disposes once, after the last of its owners, latest first and before its own allocator; a
    /// retired session makes no stage allocator and disposes what it is handed at once.</summary>
    [Fact]
    public void ASessionDisposesWhatItOwnsOnceWithItsLastOwner()
    {
        BackendSession session = BackendSessions.Create(BackendSessionRequest.Single(BackendType.Cpu));
        var allocator = (RecyclingCpuAllocator)session.Allocator;
        var order = new List<string>();
        // Each records whether the session's allocator still held its kept buffers (it is disposed after them).
        var first = new DisposableHostDevice(() => order.Add($"first, allocator live {allocator.RetainedBytes > 0}"));
        var second = new DisposableHostDevice(() => order.Add($"second, allocator live {allocator.RetainedBytes > 0}"));
        Assert.Same(first, session.Own(first));
        Assert.Same(first, session.Own(first));   // once
        session.Own(second);
        Assert.Equal(2, session.OwnedResources);

        session.Retain();
        session.Release();
        Assert.Equal(0, first.Disposals + second.Disposals);   // another owner holds it
        new Tensor(allocator, DType.Float32, RecyclingCpuAllocator.MinRecycledBytes).Dispose();
        Assert.True(allocator.RetainedBytes > 0);
        session.Release();
        Assert.Equal(1, first.Disposals);
        Assert.Equal(1, second.Disposals);
        Assert.Equal(new[] { "second, allocator live True", "first, allocator live True" }, order);
        Assert.Equal(0, allocator.RetainedBytes);   // the session's allocator went after them
        session.Release();
        Assert.Equal(1, first.Disposals);

        Assert.Throws<ObjectDisposedException>(() => session.StageAllocator(new StageAllocatorRequest(0, 1, ModelPlacementOptions.Default)));
        var late = new DisposableHostDevice();
        Assert.Throws<ObjectDisposedException>(() => session.Own(late));
        Assert.Equal(1, late.Disposals);
    }

    /// <summary>The built-in providers make the stages the model layer made before D05: on the managed CPU rank 0 is the
    /// session's allocator and a later rank a plain host allocator nobody disposes; on GGML every rank (rank 0 too) a new
    /// allocator of the session's context's rank; MLX refuses; a rank outside the degree is refused.</summary>
    [Fact]
    public void TheBuiltInProvidersMakeTheStagesTheModelLayerMade()
    {
        BackendSession cpu = BackendSessions.Create(BackendSessionRequest.Single(BackendType.Cpu));
        try
        {
            Assert.Same(cpu.Allocator, cpu.StageAllocator(new StageAllocatorRequest(0, 2, ModelPlacementOptions.Default)));
            IAllocator host = cpu.StageAllocator(new StageAllocatorRequest(1, 2, ModelPlacementOptions.Default));
            Assert.Equal(typeof(CpuAllocator), host.GetType());
            Assert.NotSame(host, cpu.StageAllocator(new StageAllocatorRequest(1, 2, ModelPlacementOptions.Default)));
            Assert.Equal(0, cpu.OwnedResources);
            Assert.Throws<ArgumentOutOfRangeException>(() => cpu.StageAllocator(new StageAllocatorRequest(2, 2, ModelPlacementOptions.Default)));
            var mlx = Assert.Throws<NotSupportedException>(() => BackendSessions.ProviderFor(BackendType.Mlx)
                .CreateStageAllocator(cpu, new StageAllocatorRequest(1, 2, ModelPlacementOptions.Default)));
            Assert.Contains("exposes one device", mlx.Message);
        }
        finally { cpu.Release(); }

        BackendSession ggml = BackendSessions.Create(BackendSessionRequest.Single(TestGates.PinnedGgmlBackend));
        try
        {
            var stage = Assert.IsType<GgmlAllocator>(ggml.StageAllocator(new StageAllocatorRequest(0, 1, ModelPlacementOptions.Default)));
            Assert.Same(ggml.NativeContext, stage.Context);
            Assert.Equal(0, stage.DeviceId);
            Assert.NotSame(ggml.Allocator, stage);
            Assert.Equal(0, ggml.OwnedResources);
        }
        finally { ggml.Release(); }
    }

    /// <summary>Direct CUDA: stage 0 is the session's allocator, stage r a CUDA allocator on the r-th layer-split device, owned by
    /// the session and disposed when it retires (before D05 nothing disposed it).</summary>
    [MultiCudaFact(2)]
    public void ADirectCudaSessionDisposesTheStageDevicesItMade()
    {
        var request = new BackendSessionRequest(BackendType.Cuda, 1, 2, null, null, ModelPlacementOptions.Default);
        BackendSession session = BackendSessions.Create(request);
        IAllocator first = session.StageAllocator(new StageAllocatorRequest(0, 2, ModelPlacementOptions.Default));
        var second = Assert.IsType<CudaAllocator>(session.StageAllocator(new StageAllocatorRequest(1, 2, ModelPlacementOptions.Default)));
        Assert.Same(session.Allocator, first);
        Assert.Equal(1, second.DeviceId);
        Assert.Equal(1, session.OwnedResources);
        session.Release();
        Assert.Throws<ObjectDisposedException>(() => second.TrimPool());
        Assert.Throws<ObjectDisposedException>(() => ((CudaAllocator)first).TrimPool());
    }

    [Fact]
    public void TheLoaderAsksTheBackendsProvider()
    {
        IBackendSessionProvider builtIn = BackendSessions.ProviderFor(BackendType.Cpu);
        var counting = new CountingProvider(builtIn);
        Assert.Same(builtIn, BackendSessions.Register(BackendType.Cpu, counting));
        try
        {
            using ModelBase model = ModelBase.Create(_model, BackendType.Cpu, ModelPlacementOptions.Default);
            Assert.Equal(1, counting.Sessions);
        }
        finally
        {
            BackendSessions.Register(BackendType.Cpu, builtIn);
        }
    }

    // ---------------------------------------------------------------- the device group belongs to the session

    /// <summary>A simulated device group that counts its disposals.</summary>
    private sealed class CountingGroup(SimulatedDeviceGroup inner) : ITensorParallelGroup, ICollectiveCounterSource
    {
        public int Disposals;
        public SimulatedDeviceGroup Inner => inner;
        public int Degree => inner.Degree;
        public bool IsActive => inner.IsActive;
        public int GlobalDegree => inner.GlobalDegree;
        public int GlobalRankOffset => inner.GlobalRankOffset;
        public int NodeCount => inner.NodeCount;
        public CollectiveCounters Collectives => inner.Collectives;
        public IAllocator GetAllocator(int rank) => inner.GetAllocator(rank);
        public void RunPerRank(Action<int> body) => ((ITensorParallelGroup)inner).RunPerRank(body);
        public void AllReduce(Tensor[] tensors)
        {
            ObjectDisposedException.ThrowIf(Disposals > 0, this);   // a model reducing through a disposed group is the bug
            inner.AllReduce(tensors);
        }
        public void Synchronize() => inner.Synchronize();
        public void Barrier() => inner.Barrier();
        public void BroadcastControl(int op, int[] payload) => inner.BroadcastControl(op, payload);
        public (int op, int[] payload) ReceiveControl() => inner.ReceiveControl();
        public void Dispose()
        {
            Disposals++;
            inner.Dispose();
        }
    }

    private static ModelPlacementOptions Tp2 => ModelPlacementOptions.Default with { TpDegree = 2 };

    /// <summary>
    /// Two tensor-parallel models on one session share its device group: disposing the first used to dispose the group (its
    /// communicator, rank allocators and dispatch state) under the second. The session owns the group now and disposes it once,
    /// with its last owner; the second model's outputs do not change when the first goes.
    /// </summary>
    [Fact]
    public void ModelsOnOneTensorParallelSessionKeepItsGroupUntilTheLastOwner()
    {
        float[] alone;
        using (ModelBase solo = new Mistral3Model(_model, BackendType.Cpu, 2, new SimulatedDeviceGroup(2)))
            alone = Logits(solo);

        var group = new CountingGroup(new SimulatedDeviceGroup(2));
        BackendSession session = BackendSessions.Create(new BackendSessionRequest(BackendType.Cpu, 2, 1, group, null, Tp2));
        ModelBase first = ModelBase.ConstructOnSessionForTests(session, () => new Mistral3Model(_model, BackendType.Cpu, 2, group));
        ModelBase second = ModelBase.ConstructOnSessionForTests(session, () => new Mistral3Model(_model, BackendType.Cpu, 2, group));
        Assert.Same(session, first.BackendSession);
        Assert.Same(session, second.BackendSession);
        Assert.Equal(3, session.References);
        Assert.Equal(1, session.OwnedGroups);
        Assert.Equal(alone, Logits(first));
        Assert.Equal(alone, Logits(second));
        Assert.Equal(alone, Logits(first));

        first.Dispose();
        Assert.Equal(0, group.Disposals);
        Assert.False(group.Inner.IsDisposed);
        Assert.Equal(alone, Logits(second));
        second.Dispose();
        Assert.Equal(0, group.Disposals);   // the caller's reference
        session.Release();
        Assert.Equal(1, group.Disposals);
        Assert.True(group.Inner.IsDisposed);
        session.Release();
        Assert.Equal(1, group.Disposals);
    }

    /// <summary>A model handed a group on its own session (a host-built local group, a multi-node group) still disposes it
    /// exactly once when it is disposed, as before; a failed second handover of the same group adds nothing.</summary>
    [Fact]
    public void AModelOnItsOwnSessionStillRetiresTheGroupItWasHanded()
    {
        var group = new CountingGroup(new SimulatedDeviceGroup(2));
        ModelBase model = new Mistral3Model(_model, BackendType.Cpu, 2, group);
        Assert.Equal(1, model.BackendSession.OwnedGroups);
        model.BackendSession.OwnGroup(group);
        Assert.Equal(1, model.BackendSession.OwnedGroups);
        model.Dispose();
        Assert.Equal(1, group.Disposals);
        Assert.True(model.BackendSession.IsRetired);

        // A retired session disposes what it is handed at once.
        var late = new CountingGroup(new SimulatedDeviceGroup(2));
        Assert.Throws<ObjectDisposedException>(() => model.BackendSession.OwnGroup(late));
        Assert.Equal(1, late.Disposals);
    }

    /// <summary>The session retires its device groups after the stage allocators it owns and before its own allocator.</summary>
    [Fact]
    public void ASessionRetiresItsGroupAfterItsStagesAndBeforeItsAllocator()
    {
        BackendSession session = BackendSessions.Create(BackendSessionRequest.Single(BackendType.Cpu));
        var allocator = (RecyclingCpuAllocator)session.Allocator;
        var order = new List<string>();
        var stage = new DisposableHostDevice(() => order.Add("stage"));
        var group = new OrderedGroup(() => order.Add($"group, allocator live {allocator.RetainedBytes > 0}"));
        session.Own(stage);
        session.OwnGroup(group);
        new Tensor(allocator, DType.Float32, RecyclingCpuAllocator.MinRecycledBytes).Dispose();
        session.Release();
        Assert.Equal(new[] { "stage", "group, allocator live True" }, order);
        Assert.Equal(0, allocator.RetainedBytes);
    }

    private sealed class OrderedGroup(Action onDispose) : ITensorParallelGroup
    {
        private readonly SimulatedDeviceGroup _inner = new(1);
        public int Degree => 1;
        public bool IsActive => false;
        public int GlobalDegree => 1;
        public int GlobalRankOffset => 0;
        public int NodeCount => 1;
        public IAllocator GetAllocator(int rank) => _inner.GetAllocator(rank);
        public void AllReduce(Tensor[] tensors) { }
        public void Synchronize() { }
        public void Barrier() { }
        public void BroadcastControl(int op, int[] payload) => throw new NotSupportedException();
        public (int op, int[] payload) ReceiveControl() => throw new NotSupportedException();
        public void Dispose() => onDispose();
    }

    // ---------------------------------------------------------------- direct CUDA: stages on the listed devices

    /// <summary>A direct-CUDA session without a device group starts on the first of the placement's layer-split devices
    /// ("1,0": GPU 1), resolved from the validated list before any device resource is made; it used to start on device 0
    /// whatever the list said, and stage 0 reused it.</summary>
    [Theory]
    [InlineData(null, 2, 0)]
    [InlineData("0,1", 2, 0)]
    [InlineData("1,0", 2, 1)]
    [InlineData("3,1,2", 3, 3)]
    [InlineData("2", 1, 0)]   // no split: the session's device stays 0
    public void ADirectCudaSessionStartsOnTheFirstLayerSplitDevice(string? devices, int stages, int expected)
    {
        var request = new BackendSessionRequest(BackendType.Cuda, 1, stages, null, null,
            ModelPlacementOptions.Default with { LayerSplitDegree = stages, LayerSplitDevices = devices });
        Assert.Equal(expected, CudaBackendSessionProvider.PrimaryDevice(request));
    }

    [Theory]
    [InlineData("1,1")]
    [InlineData("0")]
    [InlineData("0,-1")]
    public void ADirectCudaSessionRefusesAMalformedLayerSplitDeviceList(string devices)
    {
        var request = new BackendSessionRequest(BackendType.Cuda, 1, 2, null, null,
            ModelPlacementOptions.Default with { LayerSplitDegree = 2, LayerSplitDevices = devices });
        Assert.Throws<ArgumentException>(() => CudaBackendSessionProvider.PrimaryDevice(request));
    }

    /// <summary>On two GPUs, "1,0" runs stage 0 on GPU 1 and stage 1 on GPU 0 (each stage's allocator, not only its logits:
    /// both stages on one card give the same outputs), and the outputs equal "0,1"'s.</summary>
    [MultiCudaFact(2)]
    public void ADirectCudaLayerSplitRunsEachStageOnItsListedDevice()
    {
        var request = new BackendSessionRequest(BackendType.Cuda, 1, 2, null, null,
            ModelPlacementOptions.Default with { LayerSplitDegree = 2, LayerSplitDevices = "1,0" });
        BackendSession session = BackendSessions.Create(request);
        try
        {
            Assert.Equal(1, Assert.IsType<CudaAllocator>(session.Allocator).DeviceId);
            Assert.Same(session.Allocator, session.StageAllocator(new StageAllocatorRequest(0, 2, request.Placement)));
            Assert.Equal(0, Assert.IsType<CudaAllocator>(session.StageAllocator(new StageAllocatorRequest(1, 2, request.Placement))).DeviceId);
        }
        finally { session.Release(); }

        float[] Run(string devices, out int[] ids)
        {
            using ModelBase model = ModelBase.Create(_model, BackendType.Cuda,
                ModelPlacementOptions.Default with { LayerSplitDegree = 2, LayerSplitDevices = devices });
            ids = model.LayerDeviceIdsForTests();
            return Logits(model);
        }
        float[] straight = Run("0,1", out int[] straightIds);
        float[] reversed = Run("1,0", out int[] reversedIds);
        Assert.Equal(new[] { 0, 1 }, straightIds);
        Assert.Equal(new[] { 1, 0 }, reversedIds);
        Assert.Equal(straight, reversed);
    }
}
