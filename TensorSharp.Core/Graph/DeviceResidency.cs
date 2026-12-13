// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;

namespace TensorSharp.Graph
{
    /// <summary>
    /// The owner side of host bytes that backends keep device copies of (D02). A backend may keep a resident copy of a weight
    /// or a state keyed by its host address (the GGML executors' pointer cache: <see cref="GraphCapabilities.BindsHostPointers"/>)
    /// or by a quantized weight's cache key (the CUDA and MLX resident-weight caches), and keeps it after the plan that made
    /// it is gone. Whoever frees, re-pins or rewrites such bytes must drop those copies first, or the next bytes at that
    /// address bind the old copy and compute with stale values. That rule used to live in each model's cleanup code, which
    /// had to know each backend's cache (an executor capability check and <see cref="IGraphExecutor.Invalidate"/> here, a
    /// <c>CudaQuantizedOps</c> or <c>MlxQuantizedOps</c> release there). It lives here now: a backend registers how its
    /// resident weight copies are dropped (<see cref="RegisterWeightReleaser"/>, at module load), and a model releases what
    /// it owns with <see cref="ReleaseWeightCopies"/>, <see cref="ReleaseTensor"/> or a <see cref="ResidentTensorLease"/>.
    /// Nothing here synchronizes the device: the copies are dropped where their owner retires them, as before.
    /// <para>The same holds for what a backend keeps beside the copies and an owner hands back at a phase boundary (the
    /// diffusion families' stage hand-overs): every resident weight of a device (<see cref="ClearResidentWeights"/>), the
    /// copies keyed inside an owner's host ranges (<see cref="ReleaseHostRanges"/>), the shared graph scratch
    /// (<see cref="ReleaseComputeScratch"/>), an allocator's pooled device blocks (<see cref="TrimPool"/>), a backend's
    /// process-wide buffer cache (<see cref="ClearSharedCache"/>), the managed CPU backend's recycled host buffers
    /// (<see cref="TrimRecycledHostMemory"/>), an executor's kernel workspaces (<see cref="ReleaseWorkspaces"/>). Each is
    /// registered by the backend that keeps it, keyed by its allocator's (or executor's) exact type, from the backend's
    /// module initializer; an owner calls it on the allocators it holds, and a backend that registered nothing for that type
    /// is left alone. No operation makes an executor or waits for a device unless the registered one does (only
    /// <see cref="Synchronize"/> waits by itself; direct CUDA's <see cref="TrimPool"/> waits for its stream as its
    /// <c>TrimPool</c> always has).</para>
    /// </summary>
    public static class DeviceResidency
    {
        private static readonly ConcurrentDictionary<Type, Action<IAllocator, IntPtr>> s_weightReleasers = new();
        private static readonly ConcurrentDictionary<Type, Action<IAllocator>> s_weightCacheClearers = new();
        private static readonly ConcurrentDictionary<Type, Action<IAllocator, IntPtr>> s_hostCopyInvalidators = new();
        private static readonly ConcurrentDictionary<Type, HostRangeReleaser> s_hostRangeReleasers = new();
        private static readonly ConcurrentDictionary<Type, Action<IAllocator>> s_scratchReleasers = new();
        private static readonly ConcurrentDictionary<Type, Action<IAllocator>> s_poolTrimmers = new();
        private static readonly ConcurrentDictionary<Type, Action<IAllocator>> s_sharedCacheClearers = new();
        private static readonly ConcurrentDictionary<Type, Action<IAllocator>> s_recycledTrimmers = new();
        private static readonly ConcurrentDictionary<Type, Action<IAllocator>> s_synchronizers = new();
        private static readonly ConcurrentDictionary<Type, Action<IGraphExecutor>> s_workspaceReleasers = new();
        private static readonly ConcurrentDictionary<Type, Action<IGraphExecutor, int, IntPtr>> s_rankInvalidators = new();

        /// <summary>How a backend drops every copy it keeps for host bytes inside <paramref name="ranges"/> or under one of
        /// <paramref name="keys"/> (an owner's mappings, pool blocks and buffers; its weights' cache keys), and nothing else;
        /// returns how many copies went.</summary>
        public delegate int HostRangeReleaser(IAllocator allocator, IReadOnlyList<(IntPtr Base, long Length)> ranges,
            IReadOnlyList<IntPtr> keys);

        /// <summary>Registers how a backend whose allocator is <paramref name="allocatorType"/> drops the resident copy it keeps of
        /// a quantized weight under its cache key (a backend's module initializer calls this).</summary>
        public static void RegisterWeightReleaser(Type allocatorType, Action<IAllocator, IntPtr> release)
        {
            ArgumentNullException.ThrowIfNull(allocatorType);
            ArgumentNullException.ThrowIfNull(release);
            s_weightReleasers[allocatorType] = release;
        }

        /// <summary>Whether <paramref name="allocator"/>'s backend keeps resident weight copies by cache key.</summary>
        public static bool KeepsWeightCopies(IAllocator? allocator)
            => allocator != null && s_weightReleasers.ContainsKey(allocator.GetType());

        /// <summary>Drops every device copy of a weight before its host blocks are freed: the resident copy
        /// <paramref name="allocator"/>'s backend keeps under <paramref name="cacheKey"/> (where it registered one), and the copy
        /// <paramref name="executor"/> keeps of the blocks at <paramref name="hostData"/>. Without an executor named, the
        /// allocator's own executor is asked when the backend keeps no resident weight cache and that executor binds host
        /// pointers; no executor is made just to ask otherwise.</summary>
        public static void ReleaseWeightCopies(IAllocator? allocator, IntPtr cacheKey, IntPtr hostData, IGraphExecutor? executor = null)
        {
            if (allocator != null && s_weightReleasers.TryGetValue(allocator.GetType(), out var release))
            {
                if (cacheKey != IntPtr.Zero) release(allocator, cacheKey);
                Invalidate(hostData, executor);
                return;
            }
            if (executor != null) Invalidate(hostData, executor);
            else InvalidateBound(hostData, GraphExecutors.For(allocator));
        }

        /// <summary>Tells <paramref name="executor"/> the bytes at <paramref name="data"/> are going (it drops whatever copy it
        /// keeps of them; an executor that keeps none ignores it).</summary>
        public static void Invalidate(IntPtr data, IGraphExecutor? executor)
        {
            if (data != IntPtr.Zero && executor != null)
                executor.Invalidate(data);
        }

        /// <summary>Drops the copies an executor that binds host pointers keeps of the bytes at <paramref name="data"/>.</summary>
        public static void InvalidateBound(IntPtr data, IGraphExecutor? executor)
        {
            if (data != IntPtr.Zero && executor is { Capabilities.BindsHostPointers: true })
                executor.Invalidate(data);
        }

        /// <summary>Drops the device copies of <paramref name="tensor"/>'s bytes, then disposes it: the release of a tensor a
        /// graph bound by its host address. <paramref name="executor"/>, when named, is told; otherwise the tensor's allocator's
        /// executor, where it binds host pointers.</summary>
        public static void ReleaseTensor(Tensor? tensor, IGraphExecutor? executor = null)
        {
            if (tensor == null) return;
            IntPtr data = TensorComputePrimitives.GetStoragePointer(tensor);
            if (executor != null) Invalidate(data, executor);
            else InvalidateBound(data, GraphExecutors.For(tensor.Allocator));
            tensor.Dispose();
        }

        // ---- resident weights

        /// <summary>Drops the resident copy <paramref name="allocator"/>'s backend keeps of a weight under
        /// <paramref name="cacheKey"/> (where it registered a weight releaser), and nothing else: no executor is asked or made.
        /// Returns whether the backend keeps such copies.</summary>
        public static bool ReleaseResidentWeight(IAllocator? allocator, IntPtr cacheKey)
        {
            if (!TryGet(s_weightReleasers, allocator, out var release)) return false;
            if (cacheKey != IntPtr.Zero) release(allocator!, cacheKey);
            return true;
        }

        /// <summary>Registers how a backend whose allocator is <paramref name="allocatorType"/> drops every resident weight copy
        /// it keeps for one allocator's device (a stage hand-over that needs the device's whole budget).</summary>
        public static void RegisterWeightCacheClearer(Type allocatorType, Action<IAllocator> clear)
            => Register(s_weightCacheClearers, allocatorType, clear);

        /// <summary>Drops every resident weight copy <paramref name="allocator"/>'s backend keeps for its device (direct CUDA:
        /// its quantized weights and their arena). The weights' host bytes stay; the next product uploads them again.</summary>
        public static void ClearResidentWeights(IAllocator? allocator) => Run(s_weightCacheClearers, allocator);

        // ---- host bytes bound by address

        /// <summary>Registers how a backend whose allocator is <paramref name="allocatorType"/> drops the device copy it keeps
        /// of host bytes it bound by their address (a pointer cache that outlives the plan that made the copy).</summary>
        public static void RegisterHostCopyInvalidator(Type allocatorType, Action<IAllocator, IntPtr> invalidate)
            => Register(s_hostCopyInvalidators, allocatorType, invalidate);

        /// <summary>Whether <paramref name="allocator"/>'s backend keeps device copies of host bytes by their address
        /// (<see cref="RegisterHostCopyInvalidator"/>).</summary>
        public static bool KeepsHostCopies(IAllocator? allocator)
            => allocator != null && s_hostCopyInvalidators.ContainsKey(allocator.GetType());

        /// <summary>Drops the copy <paramref name="allocator"/>'s backend keeps of the host bytes at <paramref name="data"/>
        /// (bytes the host rewrote, or is about to free), where it keeps copies by address; no executor is asked or made.</summary>
        public static void InvalidateHostCopy(IAllocator? allocator, IntPtr data)
        {
            if (data != IntPtr.Zero && TryGet(s_hostCopyInvalidators, allocator, out var invalidate))
                invalidate(allocator!, data);
        }

        /// <summary>Registers how a backend whose allocator is <paramref name="allocatorType"/> releases an owner's host
        /// memory: every copy it keeps inside the owner's ranges or under its keys (<see cref="HostRangeReleaser"/>).</summary>
        public static void RegisterHostRangeReleaser(Type allocatorType, HostRangeReleaser release)
            => Register(s_hostRangeReleasers, allocatorType, release);

        /// <summary>Whether <paramref name="allocator"/>'s backend keeps copies keyed inside host ranges (an owner's release
        /// has something to drop there).</summary>
        public static bool ReleasesHostRanges(IAllocator? allocator) => TryGet(s_hostRangeReleasers, allocator, out _);

        /// <summary>Drops every copy <paramref name="allocator"/>'s backend keeps inside <paramref name="ranges"/> or under one of
        /// <paramref name="keys"/>, and nothing another owner holds; returns how many went (0 where the backend keeps none).
        /// What the backend shares between owners (graph caches) it rebuilds on the next call.</summary>
        public static int ReleaseHostRanges(IAllocator? allocator, IReadOnlyList<(IntPtr Base, long Length)> ranges,
            IReadOnlyList<IntPtr> keys)
        {
            ArgumentNullException.ThrowIfNull(ranges);
            ArgumentNullException.ThrowIfNull(keys);
            return TryGet(s_hostRangeReleasers, allocator, out var release) ? release(allocator!, ranges, keys) : 0;
        }

        // ---- scratch, pools and caches

        /// <summary>Registers how a backend whose allocator is <paramref name="allocatorType"/> releases the graph compute
        /// scratch its models share.</summary>
        public static void RegisterScratchReleaser(Type allocatorType, Action<IAllocator> release)
            => Register(s_scratchReleasers, allocatorType, release);

        /// <summary>Releases the graph compute scratch <paramref name="allocator"/>'s backend shares between its models (GGML:
        /// the reuse allocator's and the persistent graphs' compute buffers); the next graph grows it again. Shared: the caller
        /// runs it while no other model of the backend runs a step.</summary>
        public static void ReleaseComputeScratch(IAllocator? allocator) => Run(s_scratchReleasers, allocator);

        /// <summary>Registers how an allocator of <paramref name="allocatorType"/> returns the free device blocks it pooled for
        /// reuse to the driver.</summary>
        public static void RegisterPoolTrimmer(Type allocatorType, Action<IAllocator> trim)
            => Register(s_poolTrimmers, allocatorType, trim);

        /// <summary>Whether <paramref name="allocator"/> pools freed device blocks that only a trim returns to the driver.</summary>
        public static bool PoolsDeviceBlocks(IAllocator? allocator) => TryGet(s_poolTrimmers, allocator, out _);

        /// <summary>Returns the free device blocks <paramref name="allocator"/> pooled for reuse to the driver (direct CUDA:
        /// <c>TrimPool</c>, which waits for the allocator's stream first). Live tensors stay; nothing may allocate on it
        /// meanwhile. A stage boundary whose next working set has other shapes calls it.</summary>
        public static void TrimPool(IAllocator? allocator) => Run(s_poolTrimmers, allocator);

        /// <summary>Registers how a backend whose allocator is <paramref name="allocatorType"/> clears the cache of free buffers
        /// it keeps for the whole process.</summary>
        public static void RegisterSharedCacheClearer(Type allocatorType, Action<IAllocator> clear)
            => Register(s_sharedCacheClearers, allocatorType, clear);

        /// <summary>Clears the free buffers <paramref name="allocator"/>'s backend caches for the whole process (MLX: its buffer
        /// cache), not one allocator's pool: every allocator of that backend loses its cached buffers.</summary>
        public static void ClearSharedCache(IAllocator? allocator) => Run(s_sharedCacheClearers, allocator);

        /// <summary>Registers how an allocator of <paramref name="allocatorType"/> returns the host buffers it recycles.</summary>
        public static void RegisterRecycledHostTrimmer(Type allocatorType, Action<IAllocator> trim)
            => Register(s_recycledTrimmers, allocatorType, trim);

        /// <summary>Returns the host buffers <paramref name="allocator"/> kept for reuse to the C allocator (the managed CPU
        /// backend's recycling allocator: the managed executor's kept intermediates).</summary>
        public static void TrimRecycledHostMemory(IAllocator? allocator) => Run(s_recycledTrimmers, allocator);

        /// <summary>Registers how an allocator of <paramref name="allocatorType"/> waits for the work queued on its device.</summary>
        public static void RegisterSynchronizer(Type allocatorType, Action<IAllocator> synchronize)
            => Register(s_synchronizers, allocatorType, synchronize);

        /// <summary>Waits for the work queued on <paramref name="allocator"/>'s device (direct CUDA: its stream), where the
        /// backend registered a wait; elsewhere nothing.</summary>
        public static void Synchronize(IAllocator? allocator) => Run(s_synchronizers, allocator);

        // ---- executors

        /// <summary>Registers how an executor of <paramref name="executorType"/> returns its kernels' scratch to its device.</summary>
        public static void RegisterWorkspaceReleaser(Type executorType, Action<IGraphExecutor> release)
            => Register(s_workspaceReleasers, executorType, release);

        /// <summary>Returns <paramref name="executor"/>'s kernel scratch to its device (direct CUDA: the direct DiT routes'
        /// weight, activation and attention workspaces); its plans stay. A denoise that ends calls it.</summary>
        public static void ReleaseWorkspaces(IGraphExecutor? executor)
        {
            if (TryGet(s_workspaceReleasers, executor, out var release)) release(executor!);
        }

        /// <summary>Registers how an executor of <paramref name="executorType"/> that serves several devices drops device
        /// <c>rank</c>'s copy of host bytes (the device made active for the drop, and the previous one restored after).</summary>
        public static void RegisterRankInvalidator(Type executorType, Action<IGraphExecutor, int, IntPtr> invalidate)
            => Register(s_rankInvalidators, executorType, invalidate);

        /// <summary>Drops device <paramref name="rank"/>'s copy of the host bytes at <paramref name="data"/> that
        /// <paramref name="executor"/> keeps: with that device active on an executor that serves several (GGML's ranked
        /// executor), else <see cref="IGraphExecutor.Invalidate"/> as it is (a tensor executor is one a device).</summary>
        public static void InvalidateOnRank(IGraphExecutor executor, int rank, IntPtr data)
        {
            ArgumentNullException.ThrowIfNull(executor);
            if (TryGet(s_rankInvalidators, executor, out var invalidate)) invalidate(executor, rank, data);
            else executor.Invalidate(data);
        }

        private static void Register<T>(ConcurrentDictionary<Type, T> registry, Type type, T operation) where T : class
        {
            ArgumentNullException.ThrowIfNull(type);
            ArgumentNullException.ThrowIfNull(operation);
            registry[type] = operation;
        }

        private static bool TryGet<T>(ConcurrentDictionary<Type, T> registry, object? owner, out T operation) where T : class
        {
            if (owner != null && registry.TryGetValue(owner.GetType(), out T? found))
            {
                operation = found;
                return true;
            }
            operation = null!;
            return false;
        }

        private static void Run(ConcurrentDictionary<Type, Action<IAllocator>> registry, IAllocator? allocator)
        {
            if (TryGet(registry, allocator, out var operation)) operation(allocator!);
        }
    }

    /// <summary>
    /// A tensor whose host bytes graph executors may bind by address, owned for as long as the lease lives: disposing the lease
    /// drops the device copies first and the tensor after (D02's <c>BoundTensorLease</c>), so the owner never orders the two
    /// itself. A view's lease releases only the view: the bytes belong to the owner's lease.
    /// </summary>
    public sealed class ResidentTensorLease : IDisposable
    {
        private Tensor? _tensor;
        private readonly IGraphExecutor? _executor;

        public ResidentTensorLease(Tensor tensor, IGraphExecutor? executor = null)
        {
            _tensor = tensor ?? throw new ArgumentNullException(nameof(tensor));
            _executor = executor;
        }

        /// <summary>The leased tensor (null once released).</summary>
        public Tensor? Tensor => _tensor;

        public void Dispose()
        {
            Tensor? tensor = _tensor;
            _tensor = null;
            DeviceResidency.ReleaseTensor(tensor, _executor);
        }
    }
}
