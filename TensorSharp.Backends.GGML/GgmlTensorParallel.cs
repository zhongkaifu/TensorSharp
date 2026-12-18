// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
//
// Native bindings for GGML tensor parallelism: device enumeration, per-thread
// rank selection, the cross-GPU AllReduce, and the fused multi-rank matmul that
// backs column-/row-parallel linear layers.
using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace TensorSharp.GGML
{
    internal static partial class GgmlNative
    {
        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int TSGgml_GetGpuDeviceCount(int backendType);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int TSGgml_GetGpuDeviceDescription(int backendType, int deviceIndex, byte[] description, int descriptionSize);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int TSGgml_TensorParallelInit(int backendType, int[] deviceIndices, int count, int concurrentRanks);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int TSGgml_MultiDeviceInit(int backendType, int[] deviceIndices, int count);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int TSGgml_TensorParallelInitLoopback(int backendType, int count);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial long TSGgml_MultiDeviceConfiguration();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int TSGgml_ReleaseMultiDevice(long token);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int TSGgml_SetActiveDevice(int rank);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int TSGgml_GetActiveDevice();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int TSGgml_GetTensorParallelDegree();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int TSGgml_TensorParallelHasDeviceAllReduce();

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static unsafe partial int TSGgml_TensorParallelExchangeCensus(long* values, int count);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static unsafe partial int TSGgml_TensorParallelAllReduceHost(float** buffers, int rankCount, long count);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static unsafe partial int TSGgml_TensorParallelAllReduceDevice(float** buffers, int rankCount, long count);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static unsafe partial int TSGgml_TensorParallelAllReduceDeviceF32(float** buffers, int rankCount, long count);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int TSGgml_TensorParallelFusedAvailable(int rankCount);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int TSGgml_TensorParallelFusedAvailableDistributed(int rankCount);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int TSGgml_TensorParallelExecutePlans(IntPtr[] plans, int rankCount);

        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int TSGgml_TensorParallelExecutePlansDistributed(
            IntPtr[] plans, int rankCount, IntPtr crossNodeCallback, IntPtr crossNodeUser);

        // The native active rank is thread-local, so mirror it here and skip the
        // interop call when it has not changed: the per-op dispatch hook runs on
        // literally every op.
        [ThreadStatic] private static int s_cachedRank;
        [ThreadStatic] private static bool s_cachedRankValid;

        // Set while a thread is executing one rank's share of a RunPerRank body.
        //
        // ggml-cuda's VMM pool (ggml_cuda_pool_vmm) is a bump allocator with no
        // lock that asserts every free is the exact reverse of the matching
        // alloc. It lives on the backend context, so two threads inside
        // graph_compute on the SAME backend corrupt it —
        // "GGML_ASSERT(ptr == pool_addr + pool_used) failed".
        //
        // Rank fan-out is the only place this bridge runs concurrently, and it
        // is safe precisely because each thread owns a different backend. The
        // per-op dispatch hook would break that: an op whose result happens to
        // live on another rank would drag the worker onto that rank's backend
        // while its owner is still using it. So while a rank is pinned the hook
        // leaves the thread alone — the op then runs on the pinned rank's GPU,
        // which is correct (GGML tensors are host memory, any GPU computes the
        // same values) and is the placement the fan-out intended anyway.
        [ThreadStatic] private static bool s_rankPinned;

        /// <summary>Number of GPUs the given GGML backend can address.</summary>
        public static int GetGpuDeviceCount(GgmlBackendType backendType)
        {
            try { return Math.Max(0, TSGgml_GetGpuDeviceCount((int)backendType)); }
            catch (DllNotFoundException) { return 0; }
        }

        /// <summary>Adapter name of a GPU, or null when unavailable.</summary>
        public static string GetGpuDeviceDescription(GgmlBackendType backendType, int deviceIndex)
        {
            try
            {
                var buffer = new byte[256];
                if (TSGgml_GetGpuDeviceDescription((int)backendType, deviceIndex, buffer, buffer.Length) == 0)
                    return null;
                int len = Array.IndexOf(buffer, (byte)0);
                if (len < 0) len = buffer.Length;
                return System.Text.Encoding.UTF8.GetString(buffer, 0, len);
            }
            catch (DllNotFoundException) { return null; }
        }

        /// <summary>
        /// Bring up one ggml backend per listed GPU; rank r maps to
        /// <paramref name="deviceIndices"/>[r].
        /// </summary>
        public static void TensorParallelInit(GgmlBackendType backendType, int[] deviceIndices, bool concurrentRanks)
        {
            if (deviceIndices == null || deviceIndices.Length == 0)
                throw new ArgumentException("At least one device index is required.", nameof(deviceIndices));

            if (TSGgml_TensorParallelInit((int)backendType, deviceIndices, deviceIndices.Length, concurrentRanks ? 1 : 0) == 0)
            {
                throw new InvalidOperationException(GetLastErrorMessage(
                    $"Failed to initialize GGML tensor parallelism across {deviceIndices.Length} device(s)."));
            }
            s_cachedRankValid = false;
        }

        /// <summary>
        /// Bring up one ggml backend per listed GPU for a LAYER SPLIT: same device
        /// setup as <see cref="TensorParallelInit"/>, but no cross-device collective
        /// is created.
        ///
        /// A layer split never reduces across devices - each GPU owns a contiguous
        /// run of layers and only the residual crosses a boundary, through host
        /// memory - so initialising NCCL/P2P would spend the startup time and take
        /// on the lying-P2P first-collective hang risk for machinery that is never
        /// used.
        /// </summary>
        public static void MultiDeviceInit(GgmlBackendType backendType, int[] deviceIndices)
        {
            if (deviceIndices == null || deviceIndices.Length == 0)
                throw new ArgumentException("At least one device index is required.", nameof(deviceIndices));

            if (TSGgml_MultiDeviceInit((int)backendType, deviceIndices, deviceIndices.Length) == 0)
            {
                throw new InvalidOperationException(GetLastErrorMessage(
                    $"Failed to initialize {deviceIndices.Length} GGML device(s) for a layer split."));
            }
            s_cachedRankValid = false;
        }

        /// <summary>
        /// Diagnostics only: a tensor-parallel group of <paramref name="count"/> ranks that are
        /// all backend instances on ONE device, reducing through host staging. The ranks
        /// serialize on that device, so it measures nothing about speed; it lets sharded
        /// kernels be compared with their unsharded forward on a single-GPU machine.
        /// </summary>
        public static void TensorParallelInitLoopback(GgmlBackendType backendType, int count)
        {
            if (TSGgml_TensorParallelInitLoopback((int)backendType, count) == 0)
                throw new InvalidOperationException(GetLastErrorMessage(
                    $"Failed to initialize a {count}-rank loopback tensor-parallel group."));
            s_cachedRankValid = false;
        }

        /// <summary>
        /// Nonzero while a multi-device context (tensor parallelism, a layer split, loopback ranks) is live, from its init
        /// until its owner retires it (<see cref="ReleaseMultiDevice"/>): the token that context hands back. While any is
        /// live the native single-device paths (fused kernels, the prompt conveyor, the device-copy shortcuts) stay off.
        /// </summary>
        public static long MultiDeviceConfiguration() => TSGgml_MultiDeviceConfiguration();

        /// <summary>
        /// The owner of a multi-device context is done with it (<paramref name="token"/>: what
        /// <see cref="MultiDeviceConfiguration"/> said right after its init): once no other is live the single-device
        /// paths serve the next single-device context again, and the calling thread goes back to rank 0. A token from
        /// before a teardown changes nothing. True when a live context was given back.
        /// </summary>
        public static bool ReleaseMultiDevice(long token)
        {
            if (token == 0 || TSGgml_ReleaseMultiDevice(token) == 0) return false;
            // The native release put this thread back on rank 0.
            s_cachedRank = 0;
            s_cachedRankValid = true;
            return true;
        }

        /// <summary>Number of ranks the native bridge currently has initialized.</summary>
        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial void TSGgml_TensorParallelSetGlobalGeometry(int globalDegree, int rankOffset);

        /// <summary>
        /// Describe the whole tensor-parallel group to the kernels: its total
        /// rank count and the global index of this process's rank 0. Expert
        /// parallelism is sharded by the GLOBAL degree, so without this a
        /// multi-node rank sizes its expert stack by the local degree and reads
        /// past the bytes actually bound to it. No-op semantics for one node:
        /// pass the local degree and offset 0.
        /// </summary>
        public static void TensorParallelSetGlobalGeometry(int globalDegree, int rankOffset)
            => TSGgml_TensorParallelSetGlobalGeometry(globalDegree, rankOffset);

        public static int TensorParallelDegree()
        {
            return Math.Max(1, TSGgml_GetTensorParallelDegree());
        }

        /// <summary>True when a backend collective is available, including a pinned-host
        /// pipeline. The native startup diagnostics identify the actual transport.</summary>
        public static bool TensorParallelHasDeviceAllReduce()
        {
            return TSGgml_TensorParallelHasDeviceAllReduce() != 0;
        }

        /// <summary>The tensor-parallel exchanges since load (observation only; TSGgml_TensorParallelExchangeCensus): segment
        /// boundaries reduced, their bytes and wall nanoseconds, host-staged reductions, and their waits + downloads, host sums
        /// and uploads (nanoseconds); null where the library has no census.</summary>
        public static unsafe long[] TensorParallelExchangeCensus()
        {
            var values = new long[7];
            try
            {
                fixed (long* p = values) TSGgml_TensorParallelExchangeCensus(p, values.Length);
            }
            catch (EntryPointNotFoundException)
            {
                return null;
            }
            return values;
        }

        /// <summary>
        /// Select the GPU that subsequent ops on this thread run on. Cheap and
        /// idempotent — safe to call once per op.
        /// </summary>
        public static void SetActiveRank(int rank)
        {
            if (s_cachedRankValid && s_cachedRank == rank)
                return;
            if (TSGgml_SetActiveDevice(rank) == 0)
                throw new ArgumentOutOfRangeException(nameof(rank), GetLastErrorMessage($"Invalid GGML rank {rank}."));
            s_cachedRank = rank;
            s_cachedRankValid = true;
        }

        /// <summary>Current rank for this thread.</summary>
        public static int GetActiveRank()
        {
            if (s_cachedRankValid) return s_cachedRank;
            s_cachedRank = TSGgml_GetActiveDevice();
            s_cachedRankValid = true;
            return s_cachedRank;
        }

        /// <summary>
        /// Rank selection that yields to an active pin. Used by the per-op
        /// dispatch hook so it can place ops by result tensor in single-threaded
        /// code without ever moving a rank worker off its own backend.
        /// </summary>
        public static void SetActiveRankIfUnpinned(int rank)
        {
            if (s_rankPinned) return;
            SetActiveRank(rank);
        }

        /// <summary>
        /// Pin this thread to <paramref name="rank"/> for the duration of a
        /// rank fan-out. Returns the previous pin state so the caller can restore
        /// it (fan-outs can nest — a TP linear inside a TP block).
        /// </summary>
        public static bool PinRank(int rank)
        {
            bool previous = s_rankPinned;
            s_rankPinned = false;
            SetActiveRank(rank);
            s_rankPinned = true;
            return previous;
        }

        /// <summary>Restore the pin state returned by <see cref="PinRank"/>.</summary>
        public static void RestorePin(bool previous, int previousRank)
        {
            s_rankPinned = false;
            SetActiveRank(previousRank);
            s_rankPinned = previous;
        }

        /// <summary>In-place host AllReduce (sum) over one buffer per rank.</summary>
        public static unsafe void TensorParallelAllReduceHost(float** buffers, int rankCount, long count)
        {
            if (TSGgml_TensorParallelAllReduceHost(buffers, rankCount, count) == 0)
                throw new InvalidOperationException(GetLastErrorMessage("GGML tensor-parallel host AllReduce failed."));
        }

        /// <summary>
        /// In-place device AllReduce (sum) over one host buffer per rank, staged
        /// through VRAM and reduced with the backend collective. Returns false
        /// when the collective is unavailable for this payload.
        /// </summary>
        public static unsafe bool TensorParallelAllReduceDevice(float** buffers, int rankCount, long count)
        {
            return TSGgml_TensorParallelAllReduceDevice(buffers, rankCount, count) != 0;
        }

        /// <summary>Device collective without narrowing F32 partials to a lower precision.</summary>
        public static unsafe bool TensorParallelAllReduceDeviceF32(float** buffers, int rankCount, long count)
        {
            return TSGgml_TensorParallelAllReduceDeviceF32(buffers, rankCount, count) != 0;
        }

        /// <summary>
        /// True when a fused whole-model tensor-parallel graph can run: more
        /// than one rank and a device collective to reduce the per-layer
        /// partials with. False means the caller should keep its per-op forward,
        /// because every segment boundary would otherwise cost a host round trip.
        /// </summary>
        public static bool TensorParallelFusedAvailable(int rankCount)
        {
            return TSGgml_TensorParallelFusedAvailable(rankCount) != 0;
        }

        /// <summary>Fused availability for a DISTRIBUTED run: one local rank per
        /// node is valid there, because the reduction spans nodes.</summary>
        public static bool TensorParallelFusedAvailableDistributed(int rankCount)
        {
            return TSGgml_TensorParallelFusedAvailableDistributed(rankCount) != 0;
        }

        /// <summary>
        /// Element-wise sum of <paramref name="data"/> across every NODE of a
        /// distributed run, left in place on all of them. Invoked from native
        /// code at each of the fused graph's AllReduce boundaries.
        /// </summary>
        public delegate bool CrossNodeAllReduce(IntPtr user, IntPtr data, int count);

        /// <summary>
        /// The same segmented fused schedule as
        /// <see cref="TensorParallelExecutePlans"/>, but each boundary's partial
        /// is additionally reduced across the cluster through
        /// <paramref name="crossNode"/>. A multi-node run keeps the fused
        /// per-rank graphs this way instead of degrading to the per-op chain -
        /// the graph is identical, only the reduction is wider.
        /// </summary>
        public static void TensorParallelExecutePlansDistributed(IntPtr[] plans, CrossNodeAllReduce crossNode)
        {
            if (plans == null || plans.Length == 0)
                throw new ArgumentException("At least one plan is required.", nameof(plans));
            ArgumentNullException.ThrowIfNull(crossNode);
            IntPtr fn = Marshal.GetFunctionPointerForDelegate(crossNode);
            try
            {
                if (TSGgml_TensorParallelExecutePlansDistributed(plans, plans.Length, fn, IntPtr.Zero) == 0)
                    throw new InvalidOperationException(
                        GetLastErrorMessage("GGML distributed tensor-parallel plan execution failed."));
            }
            finally
            {
                GC.KeepAlive(crossNode);
            }
        }

        /// <summary>
        /// Run one fused per-rank graph plan per rank: segment k is submitted on
        /// every GPU asynchronously, its row-parallel partials are AllReduced in
        /// VRAM, then segment k+1 follows. This is the schedule llama.cpp's meta
        /// backend uses for <c>--split-mode tensor</c>, and it is what keeps the
        /// activations off the PCIe bus.
        /// </summary>
        public static void TensorParallelExecutePlans(IntPtr[] plans)
        {
            if (plans == null || plans.Length == 0)
                throw new ArgumentException("At least one plan is required.", nameof(plans));
            if (TSGgml_TensorParallelExecutePlans(plans, plans.Length) == 0)
                throw new InvalidOperationException(GetLastErrorMessage("GGML tensor-parallel plan execution failed."));
        }
    }
}
