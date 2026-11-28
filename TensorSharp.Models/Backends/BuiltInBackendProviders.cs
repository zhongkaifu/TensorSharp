// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.MLX;
using TensorSharp.Runtime;

namespace TensorSharp.Models.Backends
{
    /// <summary>
    /// The GGML backends (cpu, metal, cuda, vulkan): one GGML context (one device, or one per GPU for tensor parallelism or a
    /// layer split), reused from a supplied group that already owns it (a multi-node group, a host-built local group), and
    /// the context's tensor-parallel group. The session owns a context it made and releases its pool when retired.
    /// </summary>
    internal sealed class GgmlBackendSessionProvider : IBackendSessionProvider
    {
        public BackendSession Create(BackendSessionRequest request)
        {
            GgmlBackendType type = request.Backend switch
            {
                BackendType.GgmlCpu => GgmlBackendType.Cpu,
                BackendType.GgmlMetal => GgmlBackendType.Metal,
                BackendType.GgmlCuda => GgmlBackendType.Cuda,
                BackendType.GgmlVulkan => GgmlBackendType.Vulkan,
                _ => throw new ArgumentException($"{request.Backend} is not a GGML backend.", nameof(request)),
            };
            GgmlContext context;
            bool owns;
            IAllocator allocator;
            ITensorParallelGroup? group = request.TensorParallelGroup;
            if (type is GgmlBackendType.Cpu or GgmlBackendType.Metal)
            {
                context = new GgmlContext(new[] { 0 }, type);
                owns = true;
                allocator = new GgmlAllocator(context, 0);
            }
            else if (request.LayerSplitDegree > 1 || request.LayerSplitGroup != null)
            {
                // LAYER SPLIT: one backend per GPU and no tensor-parallel group (nothing to reduce).
                GgmlContext? shared = ModelBase.FindGgmlContext(request.LayerSplitGroup);
                context = shared ?? ModelBase.CreateGgmlContext(type, request.LayerSplitDegree, enableCollectives: false, request.Placement);
                owns = shared == null;
                allocator = request.LayerSplitGroup?.GetAllocator(0) ?? new GgmlAllocator(context, 0);
                group = null;
            }
            else
            {
                // A caller-supplied group (multi-node) already owns the multi-GPU context: reuse it rather than initializing the
                // devices a second time.
                GgmlContext? shared = ModelBase.FindGgmlContext(group);
                context = shared ?? ModelBase.CreateGgmlContext(type, request.TpDegree, placement: request.Placement);
                owns = shared == null;
                group ??= ModelBase.CreateGgmlTpGroup(context);
                allocator = group != null ? group.GetAllocator(0) : new GgmlAllocator(context, 0);
            }
            return new BackendSession(request, allocator, group, context, owns, () =>
            {
                if (allocator is IDisposable disposable) disposable.Dispose();
                // Last, after every tensor of the session's models went back to the pool: give the pool's blocks back (see
                // GgmlMemoryPool.Close). A borrowed context's owner does that.
                if (owns) context.ReleasePoolForDisposal();
            });
        }
    }

    /// <summary>The direct CUDA backend: a CUDA allocator (the supplied group's rank 0, or device 0), and the tensor-parallel
    /// group it makes for a local <c>--tp</c>, on the placement's TP device list (0..tp-1 unless one is configured).</summary>
    internal sealed class CudaBackendSessionProvider : IBackendSessionProvider
    {
        public BackendSession Create(BackendSessionRequest request)
        {
            ITensorParallelGroup? group = request.TensorParallelGroup
                ?? (request.TpDegree > 1 && request.LayerSplitGroup == null
                    ? new TensorSharp.Cuda.TensorParallelGroup((request.Placement ?? ModelPlacementOptions.Default).DeviceIds(request.TpDegree, collectives: true))
                    : null);
            ITensorParallelGroup? control = (ITensorParallelGroup?)request.LayerSplitGroup ?? group;
            IAllocator allocator = control?.GetAllocator(0) ?? new CudaAllocator(0);
            return new BackendSession(request, allocator, group, null, false, () => (allocator as IDisposable)?.Dispose());
        }
    }

    /// <summary>The MLX backend: one MLX allocator.</summary>
    internal sealed class MlxBackendSessionProvider : IBackendSessionProvider
    {
        public BackendSession Create(BackendSessionRequest request)
        {
            MlxBackend.Register();
            var allocator = new MlxAllocator(0);
            return new BackendSession(request, allocator, request.TensorParallelGroup, null, false, allocator.Dispose);
        }
    }

    /// <summary>The managed CPU backend: a recycling allocator. A step frees and allocates the same large intermediates every
    /// run: recycled, they are written in place rather than mapped, faulted in and unmapped again.</summary>
    internal sealed class CpuBackendSessionProvider : IBackendSessionProvider
    {
        public BackendSession Create(BackendSessionRequest request)
        {
            var allocator = new RecyclingCpuAllocator(BlasEnum.DotNet, request.CpuRetainedBytes);
            return new BackendSession(request, allocator, request.TensorParallelGroup, null, false,
                () => (allocator as IDisposable)?.Dispose());
        }
    }
}
