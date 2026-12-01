// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Graph;
using TensorSharp.MLX;
using TensorSharp.Models;
using TensorSharp.Models.Backends;

namespace InferenceWeb.Tests;

/// <summary>
/// Model-owned resident copies must die before their host storage and independently of the allocator/session. These
/// managed tests exercise ModelBase.Dispose with an observable cache registered through the same DeviceResidency contract
/// as MLX/CUDA; they require no native backend. The companion MlxExpertStackLifetimeTests exercises the real MLX cache.
/// </summary>
public sealed class ModelWeightLifetimeTests
{
    private sealed class CachingAllocator : CpuAllocator, IDisposable
    {
        public CachingAllocator() : base(BlasEnum.DotNet) { }
        public readonly Dictionary<IntPtr, int> Copies = new();
        public readonly List<IntPtr> Releases = new();
        public Action<IntPtr>? BeforeRelease;
        public Action? OnSynchronize;
        public int Synchronizations;
        public int Disposals;

        public int Read(IntPtr key, IntPtr data)
        {
            if (!Copies.TryGetValue(key, out int value))
                Copies.Add(key, value = Marshal.ReadInt32(data));
            return value;
        }

        public void Release(IntPtr key)
        {
            BeforeRelease?.Invoke(key);
            Releases.Add(key);
            Copies.Remove(key);
        }

        public void Dispose() => Disposals++;

        public void Synchronize()
        {
            Synchronizations++;
            OnSynchronize?.Invoke();
        }
    }

    private sealed class SharedProvider : IBackendSessionProvider, IDisposable
    {
        private readonly IBackendSessionProvider _previous;
        private readonly BackendType _backend;
        public readonly CachingAllocator Allocator = new();
        public readonly BackendSession Session;

        public SharedProvider(BackendType backend = BackendType.Cpu)
        {
            _backend = backend;
            _previous = BackendSessions.ProviderFor(backend);
            Session = new BackendSession(BackendSessionRequest.Single(backend), Allocator, null, null, false, Allocator.Dispose);
            BackendSessions.Register(backend, this);
        }

        public BackendSession Create(BackendSessionRequest request) => Session.Retain();

        public void Dispose()
        {
            BackendSessions.Register(_backend, _previous);
            Session.Release();
        }
    }

    private sealed class HostBlock : IDisposable
    {
        public IntPtr Data { get; }
        public HostBlock(int value)
        {
            Data = QuantizedWeight.AllocateBuffer(64);
            Marshal.WriteInt32(Data, value);
        }
        public void Dispose() => QuantizedWeight.FreeBuffer(Data);
    }

    private sealed class ProbeModel : ModelBase
    {
        public ProbeModel(BackendType backend = BackendType.Cpu, Action<ProbeModel>? load = null)
            : base("weight-lifetime-probe.gguf", backend, openGguf: false)
        {
            Config = new ModelConfig { Architecture = "probe", VocabSize = 8, NumLayers = 1 };
            try { load?.Invoke(this); }
            catch { Dispose(); throw; }
        }

        public StackedExpertWeights AddStack(string name, HostBlock host, bool members = true)
        {
            var stack = new StackedExpertWeights(host.Data, 2, 32, 1, 2, 36,
                isExternalView: false, ownerToken: host, ownedBuffer: IntPtr.Zero);
            _stackedExpertWeights.Add(name, stack);
            if (members)
            {
                for (int e = 0; e < stack.NumExperts; e++)
                {
                    QuantizedWeight member = QuantizedWeight.CreateExpertView(stack, e);
                    member.EnsureDeviceCacheKey();
                    _quantWeights.Add(name + "." + e, member);
                }
            }
            return stack;
        }

        public QuantizedWeight AddOwnedWeight(string name, int value)
        {
            var weight = new QuantizedWeight(BitConverter.GetBytes(value), 0, 1, 1);
            weight.EnsureDeviceCacheKey();
            _quantWeights.Add(name, weight);
            return weight;
        }

        public StackedExpertWeights AddOwnedStack(string name, int value)
        {
            IntPtr data = QuantizedWeight.AllocateBuffer(64);
            Marshal.WriteInt32(data, value);
            var stack = new StackedExpertWeights(data, 2, 32, 1, 2, 36,
                isExternalView: false, ownerToken: null, ownedBuffer: data);
            _stackedExpertWeights.Add(name, stack);
            return stack;
        }

        public void AddAlias(string name, StackedExpertWeights stack) => _stackedExpertWeights.Add(name, stack);
        public QuantizedWeight AddOwnedShard(string name, int value)
        {
            var shard = new QuantizedWeight(BitConverter.GetBytes(value), 0, 1, 1);
            shard.EnsureDeviceCacheKey();
            _tpQuantWeights.Add(name, new[] { shard });
            return shard;
        }
        public void AddShardAliases(string name, params QuantizedWeight[] shards) => _tpQuantWeights.Add(name, shards);
        public QuantizedWeight[] Members() => _quantWeights.Values.ToArray();
        protected override float[] ForwardCore(int[] tokens) => throw new NotSupportedException();
        protected override void ResetKVCacheCore() { }
    }

    static ModelWeightLifetimeTests()
    {
        DeviceResidency.RegisterWeightReleaser(typeof(CachingAllocator), (allocator, key) => ((CachingAllocator)allocator).Release(key));
        DeviceResidency.RegisterWeightCacheClearer(typeof(CachingAllocator), _ =>
            throw new InvalidOperationException("Unloading one model must not clear another model's resident weights."));
        DeviceResidency.RegisterSynchronizer(typeof(CachingAllocator), allocator => ((CachingAllocator)allocator).Synchronize());
    }

    [Fact]
    public void SharedSessionDisposalReleasesOnlyTheModelsWeightsAndStacks()
    {
        using var provider = new SharedProvider();
        using var firstHost = new HostBlock(101);
        using var secondHost = new HostBlock(202);
        using var first = new ProbeModel();
        using var second = new ProbeModel();
        StackedExpertWeights a = first.AddStack("a", firstHost);
        StackedExpertWeights b = second.AddStack("b", secondHost);
        QuantizedWeight dense = first.AddOwnedWeight("dense", 303);
        QuantizedWeight[] firstMembers = first.Members();
        IntPtr[] firstKeys = firstMembers.Select(w => w.CacheKey).Append(a.CacheKey).ToArray();
        IntPtr[] secondKeys = second.Members().Select(w => w.CacheKey).Append(b.CacheKey).ToArray();
        Assert.Equal(3, provider.Session.References);
        Assert.Same(first.BackendSession, second.BackendSession);

        foreach (QuantizedWeight weight in firstMembers.Concat(second.Members()))
            provider.Allocator.Read(weight.CacheKey, weight.Data);
        provider.Allocator.Read(a.CacheKey, a.Data);
        provider.Allocator.Read(b.CacheKey, b.Data);
        provider.Allocator.BeforeRelease = key =>
        {
            if (key == dense.CacheKey)
            {
                Assert.True(dense.HasHostData);
                Assert.Equal(303, Marshal.ReadInt32(dense.Data));
            }
        };

        first.Dispose();

        Assert.Equal(2, provider.Session.References);
        Assert.False(provider.Session.IsRetired);
        Assert.Equal(0, provider.Allocator.Disposals);
        Assert.All(firstKeys, key => Assert.False(provider.Allocator.Copies.ContainsKey(key)));
        Assert.All(secondKeys, key => Assert.True(provider.Allocator.Copies.ContainsKey(key)));
        Assert.Equal(202, provider.Allocator.Read(b.CacheKey, b.Data));
        Assert.False(dense.HasHostData);

        // An already-disposed model must not give away the other model's session reference.
        int releases = provider.Allocator.Releases.Count;
        first.Dispose();
        Assert.Equal(2, provider.Session.References);
        Assert.Equal(releases, provider.Allocator.Releases.Count);
        second.Dispose();
        Assert.Equal(1, provider.Session.References);
        Assert.Empty(provider.Allocator.Copies);
        Assert.False(provider.Session.IsRetired);
    }

    [Fact]
    public void ReusingAHostAddressWhileTheFirstModelLivesDoesNotReuseItsStackCopy()
    {
        using var provider = new SharedProvider();
        using var host = new HostBlock(17);
        using var first = new ProbeModel();
        using var second = new ProbeModel();
        StackedExpertWeights a = first.AddStack("a", host, members: false);
        Assert.Equal(17, provider.Allocator.Read(a.CacheKey, a.Data));

        // Deterministic address reuse: a repacked stack no longer needs its host mapping. The second model gets precisely
        // that address with different bytes while the first model and its device copy remain alive.
        Marshal.WriteInt32(host.Data, 29);
        StackedExpertWeights b = second.AddStack("b", host, members: false);
        Assert.Equal(a.Data, b.Data);
        Assert.NotEqual(a.Data, a.CacheKey);
        Assert.NotEqual(a.CacheKey, b.CacheKey);
        Assert.Equal(29, provider.Allocator.Read(b.CacheKey, b.Data));
        Assert.Equal(17, provider.Allocator.Read(a.CacheKey, a.Data));

        first.Dispose();
        Assert.False(provider.Allocator.Copies.ContainsKey(a.CacheKey));
        Assert.True(provider.Allocator.Copies.ContainsKey(b.CacheKey));
        Assert.Equal(29, provider.Allocator.Read(b.CacheKey, b.Data));
    }

    [Fact]
    public void SharedPrimaryAllocatorReleasesTensorParallelShardKeysBeforeTheirHandles()
    {
        // A direct-CUDA rank-0 shard is resident on the session's primary allocator, even when it appears only in
        // _tpQuantWeights. Model retirement must drop that key instead of clearing the shared CUDA arena.
        using var provider = new SharedProvider(BackendType.Cuda);
        using var first = new ProbeModel(BackendType.Cuda);
        using var survivor = new ProbeModel(BackendType.Cuda);
        QuantizedWeight shard = first.AddOwnedShard("rank-zero", 79);
        QuantizedWeight ordinary = first.AddOwnedWeight("ordinary", 83);
        first.AddShardAliases("aliases", shard, ordinary, shard);
        QuantizedWeight other = survivor.AddOwnedShard("survivor-rank-zero", 89);
        IntPtr shardKey = shard.CacheKey, ordinaryKey = ordinary.CacheKey, otherKey = other.CacheKey;
        foreach (QuantizedWeight weight in new[] { shard, ordinary, other })
            provider.Allocator.Read(weight.CacheKey, weight.Data);
        bool releasedWithLiveHandle = false;
        provider.Allocator.BeforeRelease = key =>
        {
            if (key != shardKey) return;
            Assert.Equal(shardKey, shard.CacheKey);
            Assert.True(shard.HasHostData);
            Assert.Equal(79, Marshal.ReadInt32(shard.Data));
            releasedWithLiveHandle = true;
        };

        first.Dispose();

        Assert.True(releasedWithLiveHandle);
        Assert.False(provider.Allocator.Copies.ContainsKey(shardKey));
        Assert.False(provider.Allocator.Copies.ContainsKey(ordinaryKey));
        Assert.Equal(1, provider.Allocator.Releases.Count(key => key == shardKey));
        Assert.Equal(1, provider.Allocator.Releases.Count(key => key == ordinaryKey));
        Assert.False(shard.HasHostData);
        Assert.Equal(IntPtr.Zero, shard.CacheKey);
        Assert.Equal(IntPtr.Zero, ordinary.CacheKey);
        Assert.True(other.HasHostData);
        Assert.Equal(otherKey, other.CacheKey);
        Assert.True(provider.Allocator.Copies.ContainsKey(otherKey));
        Assert.Equal(89, provider.Allocator.Read(otherKey, other.Data));
        Assert.Equal(2, provider.Session.References);
        Assert.Equal(0, provider.Allocator.Disposals);
        int releases = provider.Allocator.Releases.Count;
        first.Dispose();
        Assert.Equal(releases, provider.Allocator.Releases.Count);
        Assert.Equal(2, provider.Session.References);
        survivor.Dispose();
        Assert.Empty(provider.Allocator.Copies);
        Assert.Equal(IntPtr.Zero, other.CacheKey);
        Assert.Equal(1, provider.Session.References);
    }

    [Fact]
    public void RepeatedDisposeOfARealDecoderPreservesTheSharedSessionsOtherDecoder()
    {
        string dir = Path.Combine(Path.GetTempPath(), "ts-shared-decoder-retirement-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        BackendSession? session = null;
        ModelBase? first = null, second = null;
        int[] prompt = { 1, 2, 3, 4 }, decode = { 5, 6, 7, 8, 9, 10, 11, 12 };
        static float[] Capture(ModelBase model, int[] tokens) => (float[])model.Forward(tokens).Clone();
        try
        {
            string path = new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 2 }
                .Write(Path.Combine(dir, "decoder.gguf"));
            var expected = new float[decode.Length + 1][];
            using (ModelBase reference = ModelBase.Create(path, BackendType.Cpu))
            {
                expected[0] = Capture(reference, prompt);
                for (int step = 0; step < decode.Length; step++)
                    expected[step + 1] = Capture(reference, new[] { decode[step] });
            }
            session = BackendSessions.Create(BackendSessionRequest.Single(BackendType.Cpu));
            first = ModelBase.Create(path, session);
            second = ModelBase.Create(path, session);
            Capture(first, prompt);
            Assert.Equal(expected[0], Capture(second, prompt));
            Assert.Equal(expected[1], Capture(second, new[] { decode[0] }));
            Assert.Equal(3, session.References);
            first.Dispose();
            first.Dispose();
            Assert.Equal(2, session.References);
            Assert.False(session.IsRetired);
            // B keeps its existing KV state. Resetting here would conceal a retirement that discarded another model's KV.
            for (int step = 1; step < decode.Length; step++)
                Assert.Equal(expected[step + 1], Capture(second, new[] { decode[step] }));
            Assert.Equal(prompt.Length + decode.Length, second.CacheSeqLen);
            second.Dispose();
            Assert.Equal(1, session.References);
            Assert.False(session.IsRetired);
        }
        finally
        {
            first?.Dispose();
            second?.Dispose();
            session?.Release();
            Directory.Delete(dir, recursive: true);
        }
        Assert.True(session!.IsRetired);
    }

    [Fact]
    public void LazyStacksWithoutPerExpertMembersAreOwnedAndAliasesReleaseOnlyOnce()
    {
        using var provider = new SharedProvider();
        using var host = new HostBlock(43);
        using var model = new ProbeModel();
        StackedExpertWeights stack = model.AddStack("lazy", host, members: false);
        model.AddAlias("lazy-alias", stack);
        Assert.Empty(model.Members());
        Assert.Empty(provider.Allocator.Copies);

        // The first operation, after loading, populated this cache. No eager-preload registry saw it.
        Assert.Equal(43, provider.Allocator.Read(stack.CacheKey, stack.Data));
        model.Dispose();
        Assert.Empty(provider.Allocator.Copies);
        Assert.Equal(1, provider.Allocator.Releases.Count(k => k == stack.CacheKey));
    }

    [Fact]
    public void MlxRetirementDrainsDeviceWorkAfterEvictionAndBeforeFreeingHostWeights()
    {
        using var provider = new SharedProvider(BackendType.Mlx);
        using var model = new ProbeModel(BackendType.Mlx);
        StackedExpertWeights stack = model.AddOwnedStack("stack", 37);
        QuantizedWeight owned = model.AddOwnedWeight("owned", 41);
        IntPtr ownedKey = owned.CacheKey;
        provider.Allocator.Read(stack.CacheKey, stack.Data);
        provider.Allocator.Read(ownedKey, owned.Data);
        provider.Allocator.OnSynchronize = () =>
        {
            Assert.False(provider.Allocator.Copies.ContainsKey(stack.CacheKey));
            Assert.False(provider.Allocator.Copies.ContainsKey(ownedKey));
            Assert.True(owned.HasHostData);
            Assert.Equal(41, Marshal.ReadInt32(owned.Data));
            Assert.Equal(37, Marshal.ReadInt32(stack.Data));
        };

        model.Dispose();
        Assert.Equal(1, provider.Allocator.Synchronizations);
        Assert.False(owned.HasHostData);
        model.Dispose();
        Assert.Equal(1, provider.Allocator.Synchronizations);
    }

    [Fact]
    public void FailedDeviceSynchronizationPreservesHostStorageAndAllowsRetirementToRetry()
    {
        using var provider = new SharedProvider(BackendType.Mlx);
        using var survivorHost = new HostBlock(73);
        using var first = new ProbeModel(BackendType.Mlx);
        using var survivor = new ProbeModel(BackendType.Mlx);
        StackedExpertWeights stack = first.AddOwnedStack("owned-stack", 67);
        QuantizedWeight weight = first.AddOwnedWeight("owned-weight", 71);
        StackedExpertWeights other = survivor.AddStack("survivor", survivorHost, members: false);
        provider.Allocator.Read(stack.CacheKey, stack.Data);
        provider.Allocator.Read(weight.CacheKey, weight.Data);
        provider.Allocator.Read(other.CacheKey, other.Data);
        bool failOnce = true;
        provider.Allocator.OnSynchronize = () =>
        {
            if (failOnce)
            {
                failOnce = false;
                throw new InvalidOperationException("Injected stream synchronization failure.");
            }
        };

        var error = Assert.Throws<InvalidOperationException>(() => first.Dispose());
        Assert.Equal("Injected stream synchronization failure.", error.Message);
        Assert.Equal(3, provider.Session.References);
        Assert.False(provider.Session.IsRetired);
        Assert.True(weight.HasHostData);
        Assert.Equal(71, Marshal.ReadInt32(weight.Data));
        Assert.Equal(67, Marshal.ReadInt32(stack.Data));
        Assert.False(provider.Allocator.Copies.ContainsKey(stack.CacheKey));
        Assert.True(provider.Allocator.Copies.ContainsKey(other.CacheKey));

        provider.Allocator.OnSynchronize = null;
        first.Dispose();
        Assert.False(weight.HasHostData);
        Assert.Equal(2, provider.Session.References);
        Assert.Equal(2, provider.Allocator.Synchronizations);
        first.Dispose();
        Assert.Equal(2, provider.Session.References);
        Assert.Equal(2, provider.Allocator.Synchronizations);
        Assert.Equal(73, provider.Allocator.Read(other.CacheKey, other.Data));
        Assert.Equal(0, provider.Allocator.Disposals);
    }

    [Fact]
    public void OffloadRegistrationsRetireWithTheirModelEvenWithoutResidentCopies()
    {
        // The fake provider is the only substituted piece: ModelBase executes its real MLX retirement path without
        // initializing any MLX native library, while the registry is the real process-wide MoeExpertOffload registry.
        using var provider = new SharedProvider(BackendType.Mlx);
        using var hostA = new HostBlock(11);
        using var hostB = new HostBlock(22);
        using var first = new ProbeModel(BackendType.Mlx);
        using var second = new ProbeModel(BackendType.Mlx);
        StackedExpertWeights a = first.AddStack("a", hostA);
        StackedExpertWeights b = second.AddStack("b", hostB);
        IntPtr[] aKeys = first.Members().Select(w => w.CacheKey).Append(a.CacheKey).ToArray();
        IntPtr[] bKeys = second.Members().Select(w => w.CacheKey).Append(b.CacheKey).ToArray();
        try
        {
            foreach (IntPtr key in aKeys.Concat(bKeys)) MoeExpertOffload.RegisterOffloadable(key);
            Assert.All(aKeys.Concat(bKeys), key => Assert.True(MoeExpertOffload.IsOffloadable(key)));
            first.Dispose();
            Assert.All(aKeys, key => Assert.False(MoeExpertOffload.IsOffloadable(key)));
            Assert.All(bKeys, key => Assert.True(MoeExpertOffload.IsOffloadable(key)));
            second.Dispose();
            Assert.All(bKeys, key => Assert.False(MoeExpertOffload.IsOffloadable(key)));
        }
        finally
        {
            foreach (IntPtr key in aKeys.Concat(bKeys)) MoeExpertOffload.UnregisterOffloadable(key);
        }
    }

    [Fact]
    public void PartiallyLoadedModelReleasesItsPublishedStackAndSessionReference()
    {
        using var provider = new SharedProvider(BackendType.Mlx);
        using var survivorHost = new HostBlock(7);
        using var failedHost = new HostBlock(9);
        using var survivor = new ProbeModel(BackendType.Mlx);
        StackedExpertWeights live = survivor.AddStack("live", survivorHost, members: false);
        provider.Allocator.Read(live.CacheKey, live.Data);
        IntPtr failedKey = IntPtr.Zero;
        try
        {
            Assert.Throws<InvalidOperationException>(() => new ProbeModel(BackendType.Mlx, partial =>
            {
                StackedExpertWeights stack = partial.AddStack("partial", failedHost);
                failedKey = stack.CacheKey;
                MoeExpertOffload.RegisterOffloadable(stack.CacheKey);
                provider.Allocator.Read(stack.CacheKey, stack.Data);
                throw new InvalidOperationException("Injected failure after the first resident stack.");
            }));
            Assert.NotEqual(IntPtr.Zero, failedKey);
            Assert.False(provider.Allocator.Copies.ContainsKey(failedKey));
            Assert.False(MoeExpertOffload.IsOffloadable(failedKey));
            Assert.Equal(2, provider.Session.References);
            Assert.Equal(7, provider.Allocator.Read(live.CacheKey, live.Data));
            Assert.Equal(0, provider.Allocator.Disposals);
        }
        finally { MoeExpertOffload.UnregisterOffloadable(failedKey); }
    }
}
