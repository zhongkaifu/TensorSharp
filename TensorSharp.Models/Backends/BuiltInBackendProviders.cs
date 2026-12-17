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
            bool owns, madeGroup = false;
            IAllocator allocator;
            ITensorParallelGroup? group = request.TensorParallelGroup;
            if (type is GgmlBackendType.Cpu or GgmlBackendType.Metal && ModelBase.FindGgmlContext(group) is { IsLoopback: true } loopback)
            {
                // Loopback ranks on the one device (GgmlContext.CreateLoopback, which tests and tools build): the group's context.
                context = loopback;
                owns = false;
                allocator = group!.GetAllocator(0);
            }
            else if (type is GgmlBackendType.Cpu && ModelBase.FindGgmlContext(request.LayerSplitGroup) is { } node)
            {
                // A node of a multi-node pipeline on ggml-cpu (one stage, ModelBase.CreateGgmlLocalLayerSplitGroup): the node
                // group's context, which its stage allocates on.
                context = node;
                owns = false;
                allocator = request.LayerSplitGroup!.GetAllocator(0);
                group = null;
            }
            else if (type is GgmlBackendType.Cpu or GgmlBackendType.Metal)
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
                if (group == null)
                {
                    group = ModelBase.CreateGgmlTpGroup(context);
                    madeGroup = group != null;
                }
                allocator = group != null ? group.GetAllocator(0) : new GgmlAllocator(context, 0);
            }
            var session = new BackendSession(request, allocator, group, context, owns, () =>
            {
                if (allocator is IDisposable disposable) disposable.Dispose();
                // Last, after every tensor of the session's models went back to the pool: give the pool's blocks back (see
                // GgmlMemoryPool.Close). A borrowed context's owner does that.
                if (owns) context.ReleasePoolForDisposal();
            });
            // The group made here (its rank workers, the process's per-op rank dispatch) is the session's: it goes when the last
            // model on these devices does, not with the first.
            if (madeGroup) session.OwnGroup(group!);
            return session;
        }

        /// <summary>A stage is a rank of the session's GGML context (one backend a GPU, the placement's devices): a new
        /// allocator of that rank, rank 0 included; it holds nothing to dispose.</summary>
        public IAllocator CreateStageAllocator(BackendSession session, StageAllocatorRequest stage)
            => new GgmlAllocator((session.NativeContext as GgmlContext)!, stage.Rank);
    }

    /// <summary>The direct CUDA backend: a CUDA allocator (the supplied group's rank 0, else the first device of the placement's
    /// local whole-layer split, else device 0), and the tensor-parallel group it makes for a local <c>--tp</c>, on the
    /// placement's TP device list (0..tp-1 unless one is configured).</summary>
    internal sealed class CudaBackendSessionProvider : IBackendSessionProvider
    {
        public BackendSession Create(BackendSessionRequest request)
        {
            bool madeGroup = request.TensorParallelGroup == null && request.TpDegree > 1 && request.LayerSplitGroup == null;
            ITensorParallelGroup? group = null;
            if (madeGroup)
            {
                int[] devices = (request.Placement ?? ModelPlacementOptions.Default).DeviceIds(request.TpDegree, collectives: true);
                // More devices than the process sees: refused (exit 2, one line), not the group's unhandled exception.
                ModelBase.RefuseDevicesPastTheVisible("--tp", request.TpDegree, devices, TensorSharp.Cuda.CudaDevice.GetDeviceCount(), "CUDA",
                    "CUDA_VISIBLE_DEVICES", ModelPlacementOptions.TpDevicesVariable);
                group = new TensorSharp.Cuda.TensorParallelGroup(devices);
            }
            group ??= request.TensorParallelGroup;
            ITensorParallelGroup? control = (ITensorParallelGroup?)request.LayerSplitGroup ?? group;
            IAllocator allocator;
            try
            {
                allocator = control?.GetAllocator(0) ?? new CudaAllocator(PrimaryDevice(request));
            }
            catch
            {
                if (madeGroup) group!.Dispose();
                throw;
            }
            var session = new BackendSession(request, allocator, group, null, false, () => (allocator as IDisposable)?.Dispose());
            // The group made here (its peer communicator and every rank's allocator) is the session's: a second model on these
            // devices keeps running on it when the first is disposed.
            if (madeGroup) session.OwnGroup(group!);
            return session;
        }

        /// <summary>
        /// The device of a session without a device group: the first of the placement's local whole-layer devices
        /// (TENSORSHARP_LAYER_SPLIT_DEVICES / <c>--layer-split-devices</c>, validated: distinct, one a stage), so stage 0 runs
        /// where the placement puts it ("1,0" runs stage 0 on GPU 1), else device 0. Resolved before any device resource is
        /// made: the session's allocator used to sit on device 0 whatever the list said, and stage 0 reused it, so "1,0" put
        /// both stages on GPU 0.
        /// </summary>
        internal static int PrimaryDevice(BackendSessionRequest request)
            => request.LayerSplitDegree > 1
                ? (request.Placement ?? ModelPlacementOptions.Default).DeviceIds(request.LayerSplitDegree, collectives: false)[0]
                : 0;

        /// <summary>Stage r runs on the r-th of the placement's layer-split devices (TENSORSHARP_LAYER_SPLIT_DEVICES, else
        /// 0..N-1): the session's own allocator where it is already on that device (stage 0 of the session's placement), else a
        /// CUDA allocator of its own, which the session owns and disposes when it is retired.</summary>
        public IAllocator CreateStageAllocator(BackendSession session, StageAllocatorRequest stage)
        {
            int device = stage.Placement.DeviceIds(stage.Degree, collectives: false)[stage.Rank];
            return stage.Rank == 0 && session.Allocator is CudaAllocator { DeviceId: var primary } && primary == device
                ? session.Allocator
                : session.Own(new CudaAllocator(device));
        }
    }

    /// <summary>The MLX backend: one MLX allocator, sharing the device's resident weights with the other sessions' (each
    /// model releases its own; retiring one session leaves another session's models alone).</summary>
    internal sealed class MlxBackendSessionProvider : IBackendSessionProvider
    {
        public BackendSession Create(BackendSessionRequest request)
        {
            MlxBackend.Register();
            var allocator = MlxAllocator.ForSharedDevice(0);
            return new BackendSession(request, allocator, request.TensorParallelGroup, null, false, allocator.Dispose);
        }

        public IAllocator CreateStageAllocator(BackendSession session, StageAllocatorRequest stage)
            => throw new NotSupportedException("The mlx backend exposes one device; whole-layer placement needs several.");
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

        /// <summary>Stage 0 is the session's allocator; a later stage a separate host "device" (functional placement for tests,
        /// never a performance mode), which holds nothing to dispose.</summary>
        public IAllocator CreateStageAllocator(BackendSession session, StageAllocatorRequest stage)
            => stage.Rank == 0 ? session.Allocator : new CpuAllocator(BlasEnum.DotNet);
    }
}
