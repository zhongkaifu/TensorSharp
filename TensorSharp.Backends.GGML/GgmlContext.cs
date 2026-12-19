// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Collections.Generic;
using System.Reflection;
using System.Threading;

namespace TensorSharp.GGML
{
    public sealed class GgmlContext
    {
        internal GgmlMemoryPool MemoryPool { get; }
        private readonly bool _collectivesEnabled;

        /// <summary>
        /// Opt this CUDA TP context into a bounded host scratch pool: eight
        /// reusable blocks per rank, at most 128 blocks of 8 MiB. Allocation is
        /// lazy. Single-device and sequential layer-placement contexts retain
        /// their original policy.
        /// </summary>
        public bool ConfigureTensorParallelHostPool() =>
            _collectivesEnabled && BackendType == GgmlBackendType.Cuda &&
            MemoryPool.ConfigureCudaTensorParallel(Degree);

        /// <summary>Snapshot host-pool counters without device synchronization.</summary>
        public GgmlMemoryPoolStatistics GetHostPoolStatistics() => MemoryPool.GetStatistics();

        /// <summary>
        /// Return every pooled-but-unused host block to the operating system and report
        /// how many bytes that was. The pool keeps freed blocks so the next allocation
        /// is cheap; on a device that is about to be killed for memory, cheap is not
        /// the point.
        /// </summary>
        public long ReleasePooledMemory() => MemoryPool.Trim();

        /// <summary>The host memory this context's pool holds (handed out or kept for reuse), as (base, length) ranges: what a
        /// model releasing its device copies covers (<see cref="GgmlBasicOps.ReleaseHostRanges"/>).</summary>
        public IReadOnlyList<(IntPtr Base, long Length)> PoolRanges() => MemoryPool.BlockRanges();

        /// <summary>
        /// The model that owns this context has been disposed: release the pooled host
        /// blocks and stop pooling (see <see cref="GgmlMemoryPool.Close"/>). Only the owner
        /// may call this, after its tensors are freed and no Metal buffer wraps them any
        /// longer (ClearHostBufferCache).
        /// <para>A context over several devices (tensor parallelism, a layer split, loopback ranks) is also retired here
        /// (<see cref="GgmlNative.ReleaseMultiDevice"/>): the native single-device paths (fused kernels, the prompt conveyor,
        /// the device-copy shortcuts) stay off while any is live, and had stayed off for the rest of the process after the
        /// first, every later one-device model included.</para>
        /// </summary>
        public long ReleasePoolForDisposal()
        {
            ReleaseDevices();
            return MemoryPool.Close();
        }

        /// <summary>
        /// The owner is done with this context's devices (its models are disposed): a context over several devices is no
        /// longer live (<see cref="GgmlNative.ReleaseMultiDevice"/>), so once no other is, the native single-device paths
        /// serve the next one-device context. Once; nothing for one device. The tensor-parallel group over the context
        /// calls it when it is disposed, as <see cref="ReleasePoolForDisposal"/> does.
        /// </summary>
        internal void ReleaseDevices()
        {
            long configuration = Interlocked.Exchange(ref _multiDeviceConfiguration, 0);
            if (configuration != 0) GgmlNative.ReleaseMultiDevice(configuration);
        }

        // The token of the native multi-device context this one is (GgmlNative.MultiDeviceConfiguration right after its
        // init), until ReleaseDevices gives it back; 0 for one device.
        private long _multiDeviceConfiguration;

        public GgmlContext(int[] deviceIds, GgmlBackendType backendType)
            : this(deviceIds, backendType, enableCollectives: true)
        {
        }

        /// <param name="enableCollectives">
        /// False for a LAYER SPLIT: bring up one backend per GPU but create no
        /// cross-device collective. Each GPU runs a contiguous run of layers and
        /// the only thing that crosses a boundary is the residual, handed over
        /// through host memory, so there is nothing to AllReduce.
        /// </param>
        public GgmlContext(int[] deviceIds, GgmlBackendType backendType, bool enableCollectives)
        {
            if (deviceIds == null || deviceIds.Length == 0)
            {
                throw new ArgumentException("At least one device id is required for the GGML backend.", nameof(deviceIds));
            }

            DeviceIds = (int[])deviceIds.Clone();
            DeviceId = deviceIds[0];
            BackendType = backendType;
            _collectivesEnabled = enableCollectives && deviceIds.Length > 1;
            MemoryPool = new GgmlMemoryPool(backendType);
            MemoryPool.EnsureInitialBlocks();
            GgmlNative.EnsureAvailable(backendType);

            if (deviceIds.Length > 1)
            {
                // Several GPUs: bring up one ggml backend per GPU. Ops then select a
                // rank with GgmlNative.SetActiveDevice; tensors carry their rank
                // through GgmlAllocator.DeviceId. Used both by tensor parallelism
                // (every GPU holds a shard of every weight, collectives on) and by a
                // layer split (each GPU holds a run of whole layers, collectives off).
                if (backendType != GgmlBackendType.Cuda && backendType != GgmlBackendType.Vulkan)
                {
                    throw new NotSupportedException(
                        $"The GGML {backendType} backend exposes a single device; multi-GPU requires the CUDA or Vulkan backend.");
                }
                // The native side needs to know whether the ranks will be driven
                // concurrently: that decides whether ggml-cuda's graph capture
                // (which is process-wide and breaks under concurrent CUDA calls)
                // has to be turned off for the run.
                if (enableCollectives)
                {
                    GgmlNative.TensorParallelInit(backendType, DeviceIds, GgmlTensorParallelGroup.ParallelRanks);
                    HasDeviceAllReduce = GgmlNative.TensorParallelHasDeviceAllReduce();
                }
                else
                {
                    GgmlNative.MultiDeviceInit(backendType, DeviceIds);
                    HasDeviceAllReduce = false;
                }
                _multiDeviceConfiguration = GgmlNative.MultiDeviceConfiguration();
            }
            FinishInitialization(backendType);
        }

        private GgmlContext(GgmlBackendType backendType, int loopbackRanks)
        {
            DeviceIds = new int[loopbackRanks];   // every rank's backend instance on the one device
            DeviceId = 0;
            BackendType = backendType;
            IsLoopback = true;
            _collectivesEnabled = true;
            MemoryPool = new GgmlMemoryPool(backendType);
            MemoryPool.EnsureInitialBlocks();
            GgmlNative.EnsureAvailable(backendType);
            GgmlNative.TensorParallelInitLoopback(backendType, loopbackRanks);
            _multiDeviceConfiguration = GgmlNative.MultiDeviceConfiguration();
            HasDeviceAllReduce = false;
            FinishInitialization(backendType);
        }

        /// <summary>
        /// A context of <paramref name="ranks"/> tensor-parallel ranks on ggml-cpu's or ggml-metal's one device
        /// (TSGgml_TensorParallelInitLoopback: a backend instance a rank, every sum through host memory). It exists to check a
        /// sharded program's numerics on one device, never its speed: a model over a group of it (a
        /// <see cref="GgmlTensorParallelGroup"/>, or the local group of a multi-node one) runs its per-rank graphs as on a
        /// multi-device backend. Constructing it is the opt-in; nothing selects it by itself.
        /// </summary>
        public static GgmlContext CreateLoopback(GgmlBackendType backendType, int ranks)
        {
            if (backendType is not (GgmlBackendType.Cpu or GgmlBackendType.Metal))
                throw new ArgumentException($"Loopback ranks run on ggml-cpu or ggml-metal, not {backendType}.", nameof(backendType));
            if (ranks < 2) throw new ArgumentOutOfRangeException(nameof(ranks), "A loopback group needs at least two ranks.");
            return new GgmlContext(backendType, ranks);
        }

        /// <summary>Whether the ranks are loopback ranks on one device (<see cref="CreateLoopback"/>).</summary>
        public bool IsLoopback { get; }

        private void FinishInitialization(GgmlBackendType backendType)
        {
            OpRegistry.RegisterAssembly(Assembly.GetExecutingAssembly());

            // On Metal, default to async (lazy) GPU dispatch. This is the same model
            // llama.cpp uses: per-op `ggml_metal_graph_compute` commits its command
            // buffer and returns immediately; only the final `ggml_backend_synchronize`
            // (or a host-side data read via TensorComputePrimitives.GetFloatPointer)
            // actually waits on the GPU. With this enabled we avoid one
            // `[cmd_buf waitUntilCompleted]` (~30-100µs of driver/IPC round-trip on
            // M-series Macs) per op submitted, which dominates prefill on long
            // prompts where TensorSharp's per-op driving model would otherwise
            // submit hundreds of command buffers serially.
            //
            // Set TS_GGML_ASYNC_COMPUTE=0 to disable and fall back to the
            // eager-sync behaviour for debugging.
            var disableAsync = Environment.GetEnvironmentVariable("TS_GGML_ASYNC_COMPUTE");
            bool enableAsync = backendType == GgmlBackendType.Metal &&
                               !string.Equals(disableAsync, "0", StringComparison.Ordinal);
            GgmlNative.SetAsyncCompute(enableAsync);
            // Verify-window and batched decode rows as their one-row steps compute them (GgmlNative.SetRowInvariantDecode):
            // opt-in, it costs verify throughput. The process's setting, applied once: a caller that set the switch itself
            // (a test of the default arithmetic, or of the mode) keeps what it set.
            GgmlNative.ApplyRowInvariantDecodeEnvironment();
        }

        /// <summary>Physical device index backing rank 0.</summary>
        public int DeviceId { get; }

        /// <summary>Physical device index per rank; length == the TP degree.</summary>
        public int[] DeviceIds { get; }

        /// <summary>Number of GPUs this context spans (1 = no tensor parallelism).</summary>
        public int Degree => DeviceIds.Length;

        /// <summary>
        /// True when the backend collective passes its execution probe. This
        /// includes NCCL, P2P and ggml's pinned-host pipeline; it does not prove
        /// that transport stays on the GPUs. Native diagnostics report the route.
        /// </summary>
        public bool HasDeviceAllReduce { get; }

        public GgmlBackendType BackendType { get; }
    }
}
