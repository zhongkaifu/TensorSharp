// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Threading;
using TensorSharp.Runtime;

namespace TensorSharp.Models.Backends
{
    /// <summary>
    /// The backend resources one execution context runs on (D05): its primary allocator, its tensor-parallel device group and
    /// the backend's native context (a GGML context with its memory pool), made by the backend's provider
    /// (<see cref="BackendSessions"/>) rather than by the model. A session is reference counted: a model takes a reference
    /// when it is constructed on it and gives it back when it is disposed, and only the last owner retires what the session
    /// owns (the device group, the allocator, the native context's pool), so a draft model, a media companion or a second
    /// model sharing one device group never frees resources another still uses. The allocators of a model's whole-layer stages come from the
    /// session too (<see cref="StageAllocator"/>, made by the provider), and the ones made for it are retired with it.
    /// <para>What stays process-wide is not pretended to be per session: ggml keeps one backend type and one tensor-parallel
    /// device state per process (claimed in <see cref="ProcessSettings"/>), so two sessions of different GGML backends, or two
    /// multi-GPU GGML sessions, cannot coexist in one process; the native session handle that would lift that is later work.</para>
    /// </summary>
    public sealed class BackendSession
    {
        private readonly object _gate = new();
        private readonly Action? _retire;
        private readonly List<IDisposable> _owned = new();
        private readonly List<ITensorParallelGroup> _groups = new();
        private int _references = 1;

        internal BackendSession(BackendSessionRequest request, IAllocator allocator, ITensorParallelGroup? tensorParallelGroup,
            object? nativeContext, bool ownsNativeContext, Action? retire)
        {
            Request = request ?? throw new ArgumentNullException(nameof(request));
            Allocator = allocator ?? throw new ArgumentNullException(nameof(allocator));
            TensorParallelGroup = tensorParallelGroup;
            NativeContext = nativeContext;
            OwnsNativeContext = ownsNativeContext;
            _retire = retire;
        }

        /// <summary>What the session was made for (backend, degrees, groups, placement).</summary>
        public BackendSessionRequest Request { get; }

        public BackendType Backend => Request.Backend;

        /// <summary>The primary (rank 0) allocator.</summary>
        public IAllocator Allocator { get; }

        /// <summary>The tensor-parallel device group the session's ranks run in (the one the request supplied, or the one the
        /// provider made), or null for one device.</summary>
        public ITensorParallelGroup? TensorParallelGroup { get; }

        /// <summary>The backend's native context (a <c>GgmlContext</c> on the GGML backends), or null.</summary>
        public object? NativeContext { get; }

        /// <summary>Whether the session made its native context (and retires its pool), rather than borrowing one a supplied
        /// group owns.</summary>
        public bool OwnsNativeContext { get; }

        /// <summary>The owners holding the session.</summary>
        public int References { get { lock (_gate) return _references; } }

        /// <summary>The last owner gave the session back and its resources are retired.</summary>
        public bool IsRetired { get { lock (_gate) return _references == 0; } }

        /// <summary>Whether the caller holds the only reference (its release retires the session).</summary>
        public bool IsLastReference { get { lock (_gate) return _references == 1; } }

        /// <summary>Takes another reference (a second model on the same devices).</summary>
        public BackendSession Retain()
        {
            lock (_gate)
            {
                if (_references == 0) throw new ObjectDisposedException(nameof(BackendSession), "The backend session was retired.");
                _references++;
                return this;
            }
        }

        /// <summary>Gives a reference back; the last one retires what the session owns (the stage allocators it made, latest
        /// first, then the device groups it owns, then the allocator, then the native context's pool), after every model on it
        /// returned its tensors.</summary>
        public void Release()
        {
            IDisposable[] owned;
            ITensorParallelGroup[] groups;
            lock (_gate)
            {
                if (_references == 0) return;
                if (--_references > 0) return;
                owned = _owned.ToArray();
                _owned.Clear();
                groups = _groups.ToArray();
                _groups.Clear();
            }
            try
            {
                for (int i = owned.Length - 1; i >= 0; i--) owned[i].Dispose();
            }
            finally
            {
                try
                {
                    for (int i = groups.Length - 1; i >= 0; i--) groups[i].Dispose();
                }
                finally { _retire?.Invoke(); }
            }
        }

        /// <summary>
        /// Makes the session the owner of <paramref name="group"/>: the device group its provider made for it (a local
        /// <c>--tp</c>), or a group a model was handed (a host-built local group, a multi-node group) whose disposal used to be
        /// the model's. The session disposes it once, when its last owner retires it, after the stage allocators and before its
        /// own allocator. A device group is the session's, not one model's: a second model on the same devices (a draft model, a
        /// media companion, another chat model) runs on its communicator, rank allocators and dispatch state after the first is
        /// disposed. Handing over the same group again is a no-op; a retired session disposes what it is handed at once.
        /// </summary>
        public void OwnGroup(ITensorParallelGroup group)
        {
            ArgumentNullException.ThrowIfNull(group);
            lock (_gate)
            {
                if (_references > 0)
                {
                    if (!_groups.Contains(group)) _groups.Add(group);
                    return;
                }
            }
            group.Dispose();
            throw new ObjectDisposedException(nameof(BackendSession), "The backend session was retired.");
        }

        /// <summary>The provider that made the session (the one the registry gave the loader), which makes its stage allocators;
        /// null for a session a provider made outside the registry, which asks the backend's registered one.</summary>
        internal IBackendSessionProvider? Provider { get; set; }

        /// <summary>
        /// The allocator of local whole-layer stage <see cref="StageAllocatorRequest.Rank"/> (D05: made by the backend's
        /// provider, not by the model): rank 0 is the session's own first device where the backend has one allocator a device,
        /// a later rank the device the request's placement names for it. What the provider makes for it, the session owns and
        /// retires with itself (<see cref="Own"/>); a model never disposes it. Every call asks the provider again, as each
        /// model's stages had their own allocators.
        /// </summary>
        public IAllocator StageAllocator(StageAllocatorRequest stage)
        {
            if (stage.Degree < 1 || (uint)stage.Rank >= (uint)stage.Degree)
                throw new ArgumentOutOfRangeException(nameof(stage), $"Stage {stage.Rank} of {stage.Degree}.");
            if (IsRetired) throw new ObjectDisposedException(nameof(BackendSession), "The backend session was retired.");
            IBackendSessionProvider provider = Provider ?? BackendSessions.ProviderFor(Backend);
            return provider.CreateStageAllocator(this, stage)
                ?? throw new InvalidOperationException($"The {Backend} provider made no allocator for stage {stage.Rank}.");
        }

        /// <summary>Hands <paramref name="resource"/> (a stage allocator a provider made for the session) to the session, which
        /// disposes it when it is retired, before its own allocator. Disposed at once on a session already retired.</summary>
        public T Own<T>(T resource) where T : class, IDisposable
        {
            ArgumentNullException.ThrowIfNull(resource);
            lock (_gate)
            {
                if (_references > 0)
                {
                    if (!_owned.Contains(resource)) _owned.Add(resource);
                    return resource;
                }
            }
            resource.Dispose();
            throw new ObjectDisposedException(nameof(BackendSession), "The backend session was retired.");
        }

        /// <summary>The resources the session will retire with itself, beside its allocator and native context (a test seam).</summary>
        internal int OwnedResources { get { lock (_gate) return _owned.Count; } }

        /// <summary>The device groups the session will retire with itself (<see cref="OwnGroup"/>; a test seam).</summary>
        internal int OwnedGroups { get { lock (_gate) return _groups.Count; } }
    }

    /// <summary>What a model asks its session for, one whole-layer stage at a time (D05): the allocator of local stage
    /// <paramref name="Rank"/> of <paramref name="Degree"/>, on the device the model's <paramref name="Placement"/> gives that
    /// stage (<see cref="ModelPlacementOptions.DeviceIds"/> without collectives, where the backend has a device a stage).</summary>
    public readonly record struct StageAllocatorRequest(int Rank, int Degree, ModelPlacementOptions Placement);

    /// <summary>What a model asks its backend's provider for (D05).</summary>
    /// <param name="Backend">The backend.</param>
    /// <param name="TpDegree">Tensor-parallel ranks on this node.</param>
    /// <param name="LayerSplitDegree">Whole-layer stages on this node.</param>
    /// <param name="TensorParallelGroup">A tensor-parallel group the host supplied (a multi-node group, a local one it built), or
    /// null.</param>
    /// <param name="LayerSplitGroup">A layer-split group the host supplied, or null.</param>
    /// <param name="Placement">The model's placement (device lists).</param>
    /// <param name="CpuRetainedBytes">How much the managed CPU allocator keeps for reuse.</param>
    public sealed record BackendSessionRequest(BackendType Backend, int TpDegree, int LayerSplitDegree,
        ITensorParallelGroup? TensorParallelGroup, ILayerSplitGroup? LayerSplitGroup, ModelPlacementOptions Placement,
        long CpuRetainedBytes = ModelBase.CpuRetainedBytes)
    {
        /// <summary>A one-device session of <paramref name="backend"/>.</summary>
        public static BackendSessionRequest Single(BackendType backend)
            => new(backend, 1, 1, null, null, ModelPlacementOptions.Default);
    }

    /// <summary>Makes the sessions of one or more backends (D05: the backend's creation, out of the model layer).</summary>
    public interface IBackendSessionProvider
    {
        BackendSession Create(BackendSessionRequest request);

        /// <summary>The allocator of local whole-layer stage <paramref name="stage"/> of <paramref name="session"/> (a session
        /// this provider made): the session's own allocator, or one made for the stage's device and handed to the session
        /// (<see cref="BackendSession.Own"/>) when it must be disposed. A backend without whole-layer stages refuses.</summary>
        IAllocator CreateStageAllocator(BackendSession session, StageAllocatorRequest stage)
            => throw new NotSupportedException($"The {session.Backend} backend makes no whole-layer stage devices.");
    }

    /// <summary>
    /// The backend providers, by backend (D05). The built-in ones (GGML, direct CUDA, MLX, the managed CPU) are registered
    /// here, the composition the hosts get by default; a host may register its own for a backend (a test double, an
    /// instrumented provider). Models ask for their sessions here and no longer build allocators, contexts or device groups.
    /// </summary>
    public static class BackendSessions
    {
        private static readonly ConcurrentDictionary<BackendType, IBackendSessionProvider> s_providers = new();
        private static long s_created;

        static BackendSessions()
        {
            var ggml = new GgmlBackendSessionProvider();
            foreach (BackendType b in new[] { BackendType.GgmlCpu, BackendType.GgmlMetal, BackendType.GgmlCuda, BackendType.GgmlVulkan })
                s_providers[b] = ggml;
            s_providers[BackendType.Cuda] = new CudaBackendSessionProvider();
            s_providers[BackendType.Mlx] = new MlxBackendSessionProvider();
            s_providers[BackendType.Cpu] = new CpuBackendSessionProvider();
        }

        /// <summary>Sessions made so far (every provider's).</summary>
        public static long Created => Interlocked.Read(ref s_created);

        /// <summary>Registers <paramref name="provider"/> for <paramref name="backend"/>; returns the one it replaces.</summary>
        public static IBackendSessionProvider? Register(BackendType backend, IBackendSessionProvider provider)
        {
            ArgumentNullException.ThrowIfNull(provider);
            IBackendSessionProvider? previous = s_providers.TryGetValue(backend, out var p) ? p : null;
            s_providers[backend] = provider;
            return previous;
        }

        /// <summary>The provider of <paramref name="backend"/>.</summary>
        public static IBackendSessionProvider ProviderFor(BackendType backend)
            => s_providers.TryGetValue(backend, out var provider) ? provider : throw new ArgumentException($"Unsupported backend: {backend}");

        /// <summary>A new session for <paramref name="request"/> from its backend's provider.</summary>
        public static BackendSession Create(BackendSessionRequest request)
        {
            ArgumentNullException.ThrowIfNull(request);
            IBackendSessionProvider provider = ProviderFor(request.Backend);
            BackendSession session = provider.Create(request);
            if (session.Backend != request.Backend)
                throw new InvalidOperationException($"The {request.Backend} provider made a {session.Backend} session.");
            // The provider the loader asked makes the session's stage allocators too (a host's wrapper sees them).
            session.Provider = provider;
            Interlocked.Increment(ref s_created);
            return session;
        }
    }
}
