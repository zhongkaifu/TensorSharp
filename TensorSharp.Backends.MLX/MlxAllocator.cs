using System;
using System.Collections.Generic;
using System.Threading;

namespace TensorSharp.MLX
{
    [Serializable]
    public sealed class MlxAllocator : IAllocator, IDeviceMemoryInfo, IDisposable
    {
        // The resident weights (MlxQuantizedOps' cache) are keyed by device, not by allocator. The backend sessions' allocators
        // (ForSharedDevice: one a model, as the hosts load them) share the device: each model releases its own keys when it
        // retires, and only the device's last session allocator drops what is left. Clearing the device whenever one went
        // freed every other live model's weights: a model kept loaded beside one disposed failed its next step ("not
        // preloaded ... no host data"), since its preloaded weights had given their host bytes back. A standalone allocator
        // (a tool's, a test's) still clears the device when disposed: its callers key weights by host addresses they free.
        private static readonly object s_sharedGate = new();
        private static readonly Dictionary<int, int> s_sharedByDevice = new();

        private readonly bool sharesDevice;
        private int disposed;

        public MlxAllocator(int deviceId = 0)
            : this(deviceId, sharesDevice: false)
        {
        }

        private MlxAllocator(int deviceId, bool sharesDevice)
        {
            MlxBackend.Register();
            MlxBackend.EnsureAvailable(deviceId);
            DeviceId = deviceId;
            // MLX latches its GEMM precision on its first GEMM, once per process (D04: process scope): the precision this
            // process runs with is claimed when the first allocator comes up, so a family that needs another one later
            // (LTX 2.5's Float32 denoiser) is told instead of silently running with this one.
            string tf32 = Environment.GetEnvironmentVariable("MLX_ENABLE_TF32");
            ProcessSettings.TryClaim("MLX_ENABLE_TF32", string.IsNullOrWhiteSpace(tf32) ? "default" : tf32.Trim(), "the MLX backend", out _);
            // Counted last: a constructor that threw made no allocator to dispose.
            this.sharesDevice = sharesDevice;
            if (sharesDevice)
            {
                lock (s_sharedGate)
                    s_sharedByDevice[deviceId] = s_sharedByDevice.TryGetValue(deviceId, out int live) ? live + 1 : 1;
            }
        }

        /// <summary>An allocator that shares <paramref name="deviceId"/>'s resident weights with the device's other shared
        /// allocators (a backend session's: its models release their own weights when they retire). Its disposal clears the
        /// device only when no other shared allocator of the device is live.</summary>
        public static MlxAllocator ForSharedDevice(int deviceId = 0) => new(deviceId, sharesDevice: true);

        public BlasEnum BlasEnum => BlasEnum.MLX;

        public int DeviceId { get; }

        public Storage Allocate(DType elementType, long elementCount)
        {
            ThrowIfDisposed();
            return new MlxStorage(this, elementType, elementCount);
        }

        public float GetAllocatedMemoryRatio()
        {
            return 0.0f;
        }

        public MlxMemorySnapshot GetMemorySnapshot()
        {
            return MlxBackend.GetMemorySnapshot();
        }

        /// <summary>The device room (<see cref="MlxNative.TryGetDeviceRoom"/>): MLX's memory limit less its live arrays.</summary>
        public bool TryGetDeviceMemory(out long freeBytes, out long totalBytes) => MlxNative.TryGetDeviceRoom(out freeBytes, out totalBytes);

        /// <summary>MLX's arrays are the host's memory (unified memory).</summary>
        public bool SharesHostMemory => true;

        /// <summary>Shared allocators (<see cref="ForSharedDevice"/>) of <paramref name="deviceId"/> made and not yet disposed
        /// in this process.</summary>
        internal static int LiveSharedAllocators(int deviceId)
        {
            lock (s_sharedGate)
                return s_sharedByDevice.TryGetValue(deviceId, out int live) ? live : 0;
        }

        private void ThrowIfDisposed()
        {
            if (Volatile.Read(ref disposed) != 0)
                throw new ObjectDisposedException(nameof(MlxAllocator));
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref disposed, 1) != 0)
                return;

            if (!sharesDevice)
            {
                MlxQuantizedOps.ClearDeviceCache(DeviceId);
            }
            else
            {
                lock (s_sharedGate)
                {
                    int live = s_sharedByDevice[DeviceId] - 1;
                    if (live > 0)
                    {
                        // Another session's models may be live: their resident weights stay (each owner releases its own).
                        s_sharedByDevice[DeviceId] = live;
                    }
                    else
                    {
                        // The last one drops whatever no owner released, under the gate: a session made meanwhile (a model
                        // loading while this one unloads) waits, so the clear cannot take the weights it preloads.
                        s_sharedByDevice.Remove(DeviceId);
                        MlxQuantizedOps.ClearDeviceCache(DeviceId);
                    }
                }
            }
            // MLX's buffer cache holds only freed buffers, never a live array: always safe to return.
            MlxBackend.ClearCache();
        }
    }
}
