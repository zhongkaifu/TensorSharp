using System;
using System.Runtime.InteropServices;
using TensorSharp.Cuda.Interop;

namespace TensorSharp.Cuda
{
    [Serializable]
    public sealed unsafe class CudaStorage : Storage
    {
        private readonly object sync = new object();
        private IntPtr hostBuffer;
        private IntPtr deviceBuffer;
        private long deviceAllocationBytes;
        private bool hostDirty;
        private bool deviceDirty;

        /// <summary>Set by the finalizer before RefCounted's calls <see cref="Destroy"/>: that release runs on the GC's finalizer
        /// thread, concurrently with whatever thread disposes the allocator.</summary>
        private volatile bool finalizing;

        ~CudaStorage() => finalizing = true;

        public CudaStorage(CudaAllocator allocator, DType elementType, long elementCount)
            : base(allocator, elementType, elementCount)
        {
            AllocatorImpl = allocator ?? throw new ArgumentNullException(nameof(allocator));
            if (ByteLength < 0)
                throw new ArgumentOutOfRangeException(nameof(elementCount));

            AllocatorImpl.Context.MakeCurrent();
            deviceBuffer = AllocatorImpl.RentDeviceMemory(ByteLength, out deviceAllocationBytes);
        }

        internal CudaAllocator AllocatorImpl { get; }

        internal IntPtr DeviceBuffer => deviceBuffer;

        /// <summary>True while host writes (through <see cref="PtrAtElement"/> and friends) are not
        /// on the device yet; <see cref="EnsureDeviceCurrent"/> uploads them.</summary>
        internal bool IsHostDirty => hostDirty;

        public int DeviceId => AllocatorImpl.DeviceId;

        protected override void Destroy()
        {
            lock (sync)
            {
                if (deviceBuffer != IntPtr.Zero)
                {
                    // A storage that outlives its context reaches here from the GC
                    // finalizer thread, after (or while) the allocator is disposed and the
                    // primary context released. Releasing the context already freed every
                    // allocation made against it, so making it current (or returning the
                    // buffer to a pool whose device memory is gone) would throw
                    // ObjectDisposedException out of a finalizer and abort the process:
                    // drop the pointer then. From the finalizer thread the check and the
                    // return run under the allocator's lifetime lock, which its Dispose holds
                    // for the whole teardown, so the context cannot be released between them.
                    if (finalizing)
                        AllocatorImpl.ReturnFinalizedStorageMemory(deviceBuffer, deviceAllocationBytes);
                    else if (!AllocatorImpl.Context.IsDisposed)
                    {
                        AllocatorImpl.Context.MakeCurrent();
                        AllocatorImpl.ReturnDeviceMemory(deviceBuffer, deviceAllocationBytes);
                    }
                    deviceBuffer = IntPtr.Zero;
                    deviceAllocationBytes = 0;
                }

                if (hostBuffer != IntPtr.Zero)
                {
                    // If a CUDA graph capture is active, a captured HtoD copy may
                    // reference this host mirror; donate it to the capture owner
                    // (freed when the cached graph is evicted) instead of freeing.
                    CudaGraphCapture.OnHostBufferOrphaned(AllocatorImpl, hostBuffer, out bool donated);
                    if (!donated)
                        NativeMemory.AlignedFree(hostBuffer.ToPointer());
                    hostBuffer = IntPtr.Zero;
                }
            }
        }

        /// <summary>Free a host mirror previously donated to a CUDA graph cache
        /// entry by <see cref="Destroy"/> during capture.</summary>
        internal static void FreeDonatedHostBuffer(IntPtr hostBuffer)
        {
            if (hostBuffer != IntPtr.Zero)
                NativeMemory.AlignedFree(hostBuffer.ToPointer());
        }

        public override string LocationDescription()
        {
            return $"CUDA:{DeviceId}";
        }

        public override IntPtr PtrAtElement(long index)
        {
            ThrowIfDisposed();
            ValidateElementRange(index, 0);

            // Existing TensorSharp model code may mutate through raw pointers. Treat
            // every pointer checkout as a possible host-side write so the next CUDA
            // dispatch refreshes device memory before using this storage as input.
            SyncHostFromDevice();
            hostDirty = true;
            return HostPtrAtElementUnchecked(index);
        }

        public override IntPtr PtrAtElementForRead(long index)
        {
            ThrowIfDisposed();
            ValidateElementRange(index, 0);

            // Read-only checkout: refresh the host mirror without marking it newer than the
            // device copy. Host writes still waiting for an upload stay pending, and a clean
            // host copy stays clean, so the next K/V append (which uploads a host-dirty cache
            // before writing its rows) does not re-upload the whole unchanged cache.
            SyncHostFromDevice();
            return HostPtrAtElementUnchecked(index);
        }

        public override IntPtr PtrAtElementForOverwrite(long index)
        {
            ThrowIfDisposed();
            ValidateElementRange(index, 0);

            // The caller replaces every element, so the device copy (often never
            // written) is not read back first; the host becomes the current copy.
            lock (sync)
            {
                EnsureHostBuffer();
                hostDirty = true;
                deviceDirty = false;
            }
            return HostPtrAtElementUnchecked(index);
        }

        internal IntPtr DevicePtrAtElement(long index)
        {
            ThrowIfDisposed();
            ValidateElementRange(index, 0);
            return AddBytes(deviceBuffer, checked(index * ElementType.Size()));
        }

        /// <summary>The device address of <paramref name="t"/>'s first element (its storage offset), or zero for no tensor: the
        /// raw pointer the direct-CUDA kernels take.</summary>
        internal static IntPtr DevicePtrOf(Tensor t)
            => t == null ? IntPtr.Zero : ((CudaStorage)t.Storage).DevicePtrAtElement(t.StorageOffset);

        public override void EnsureDeviceCurrent()
        {
            ThrowIfDisposed();
            if (ByteLength == 0)
                return;

            lock (sync)
            {
                if (!hostDirty)
                    return;

                CudaGraphCapture.OnCapturedHostUpload(AllocatorImpl, ByteLength);
                long t0 = CudaProfileCounters.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                AllocatorImpl.Context.MakeCurrent();
                // Large uploads through the allocator's page-locked ring: from the pageable mirror the driver first waited for the
                // stream's earlier work (CudaUploadStaging).
                if (ByteLength < CudaUploadStaging.MinBytes
                    || !AllocatorImpl.UploadStaging.TryUpload(deviceBuffer, hostBuffer, ByteLength, AllocatorImpl.Stream.Handle))
                    CudaDriverApi.cuMemcpyHtoDAsync(
                        deviceBuffer,
                        hostBuffer,
                        new UIntPtr((ulong)ByteLength),
                        AllocatorImpl.Stream.Handle).ThrowOnError();
                hostDirty = false;
                deviceDirty = false;
                if (CudaProfileCounters.Enabled)
                    CudaProfileCounters.RecordSync("HtoD(async)", ByteLength, System.Diagnostics.Stopwatch.GetTimestamp() - t0);
            }
        }

        /// <summary>Copies <paramref name="byteCount"/> bytes from host memory straight into the
        /// device copy at <paramref name="storageIndex"/>, on the allocator's stream after its
        /// earlier work, and waits for it (the source may be reused on return). The device copy
        /// becomes the current one; no host mirror is touched.</summary>
        public void CopyToDevice(long storageIndex, IntPtr src, long byteCount)
        {
            ThrowIfDisposed();
            if (src == IntPtr.Zero && byteCount > 0)
                throw new ArgumentNullException(nameof(src));
            ValidateByteRange(storageIndex, byteCount);
            EnsureDeviceCurrent();
            lock (sync)
            {
                AllocatorImpl.Context.MakeCurrent();
                // The source may be a model file's mapping with page-locked ranges a copy must not span (CudaHostPins).
                CudaHostPins.CopyToDevice(DevicePtrAtElement(storageIndex), src, byteCount, AllocatorImpl.Stream.Handle).ThrowOnError();
                CudaDriverApi.cuStreamSynchronize(AllocatorImpl.Stream.Handle).ThrowOnError();
                deviceDirty = true;
                hostDirty = false;
            }
        }

        /// <summary>The host writes not yet on the device copied to <paramref name="destination"/> (pinned memory a recorded
        /// step's copy node reads; <see cref="ByteLength"/> bytes) instead of uploaded now. The device copy counts as the
        /// current one from here (the recorded copy delivers these bytes before any kernel reads them).</summary>
        internal unsafe void TakeHostWrites(IntPtr destination)
        {
            ThrowIfDisposed();
            lock (sync)
            {
                if (hostDirty && hostBuffer != IntPtr.Zero)
                    Buffer.MemoryCopy(hostBuffer.ToPointer(), destination.ToPointer(), ByteLength, ByteLength);
                hostDirty = false;
                deviceDirty = true;
            }
        }

        internal void MarkDeviceModified()
        {
            ThrowIfDisposed();
            deviceDirty = true;
            hostDirty = false;
        }

        internal void SyncHostFromDevice()
        {
            ThrowIfDisposed();
            if (ByteLength == 0)
                return;

            lock (sync)
            {
                // Fast path: device hasn't been written AND the host mirror already
                // exists → the host copy is current, nothing to do.
                // When hostBuffer is still null (device-only storage that was never
                // checked out to the host) we MUST fall through and allocate + copy,
                // otherwise GetElementAsFloat / PtrAtElement dereference a null
                // hostBuffer → NullReferenceException.
                if (!deviceDirty && hostBuffer != IntPtr.Zero)
                    return;

                long t0 = CudaProfileCounters.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                EnsureHostBuffer();
                AllocatorImpl.Context.MakeCurrent();
                CudaDriverApi.cuMemcpyDtoHAsync(
                    hostBuffer,
                    deviceBuffer,
                    new UIntPtr((ulong)ByteLength),
                    AllocatorImpl.Stream.Handle).ThrowOnError();
                AllocatorImpl.Stream.Synchronize();
                deviceDirty = false;
                hostDirty = false;
                if (CudaProfileCounters.Enabled)
                    CudaProfileCounters.RecordSync("DtoH(sync)", ByteLength, System.Diagnostics.Stopwatch.GetTimestamp() - t0);
            }
        }

        internal void CopyDeviceFrom(CudaStorage src)
        {
            if (src == null)
                throw new ArgumentNullException(nameof(src));
            if (src.ByteLength != ByteLength)
                throw new ArgumentException("CUDA device copy requires equal byte lengths.", nameof(src));

            CopyDeviceFrom(src, 0, 0, ByteLength);
        }

        // Cached device-pair peer accessibility. On topologies without P2P
        // (vGPU, no-NVLink consumer cards) a direct device-to-device copy is
        // invalid and must go through host memory instead.
        private static readonly System.Collections.Concurrent.ConcurrentDictionary<(int, int), bool> _peerAccessCache = new();

        /// <summary>
        /// Force all cross-GPU transfers through host staging, bypassing P2P
        /// entirely. Set TENSORSHARP_TP_DISABLE_P2P=1 to make peer-capable
        /// hardware take exactly the code path that no-peer hardware (A16 vGPU
        /// profiles, consumer cards) takes. Slower, but useful for isolating
        /// whether a multi-GPU defect lives in the P2P DMA path.
        /// </summary>
        internal static readonly bool DisableP2P =
            string.Equals(Environment.GetEnvironmentVariable("TENSORSHARP_TP_DISABLE_P2P"), "1", StringComparison.Ordinal);

        /// <summary>
        /// Called by <see cref="CudaP2PCommunicator"/> when the P2P DMA self-test
        /// detects that a device pair reports peer-accessible but the actual
        /// cuMemcpyPeer round-trip produces corrupt data (seen on some L4 PCIe
        /// topologies where IOMMU, BAR1 sizing, or switch configuration silently
        /// breaks P2P DMA). Forces the pair through host staging permanently.
        /// </summary>
        internal static void MarkPeerAccessFailed(int deviceA, int deviceB)
        {
            _peerAccessCache[(deviceA, deviceB)] = false;
            _peerAccessCache[(deviceB, deviceA)] = false;
        }

        private static bool CanAccessPeer(int srcDevice, int dstDevice)
        {
            if (srcDevice == dstDevice)
                return true;
            if (DisableP2P)
                return false;
            return _peerAccessCache.GetOrAdd((srcDevice, dstDevice), key =>
            {
                try
                {
                    int fwd = 0, rev = 0;
                    CudaDriverApi.cuDeviceCanAccessPeer(out fwd, key.Item1, key.Item2);
                    CudaDriverApi.cuDeviceCanAccessPeer(out rev, key.Item2, key.Item1);
                    return fwd == 1 && rev == 1;
                }
                catch
                {
                    return false; // conservative: stage through host
                }
            });
        }

        internal void CopyDeviceFrom(CudaStorage src, long destinationByteOffset, long sourceByteOffset, long byteCount)
        {
            if (src == null)
                throw new ArgumentNullException(nameof(src));
            if (destinationByteOffset < 0 || sourceByteOffset < 0 || byteCount < 0 ||
                destinationByteOffset + byteCount > ByteLength ||
                sourceByteOffset + byteCount > src.ByteLength)
            {
                throw new ArgumentOutOfRangeException(nameof(byteCount));
            }

            if (byteCount == 0)
                return;

            src.EnsureDeviceCurrent();
            // Host writes not yet on the device reach it first unless the copy overwrites every byte: the device copy is the
            // current one after it, and the bytes outside the copied range would otherwise be the device's stale ones.
            if (destinationByteOffset != 0 || byteCount != ByteLength)
                EnsureDeviceCurrent();
            AllocatorImpl.Context.MakeCurrent();
            IntPtr dst = AddBytes(deviceBuffer, destinationByteOffset);
            IntPtr source = AddBytes(src.deviceBuffer, sourceByteOffset);
            if (ReferenceEquals(AllocatorImpl, src.AllocatorImpl))
            {
                CudaDriverApi.cuMemcpyDtoDAsync(
                    dst,
                    source,
                    new UIntPtr((ulong)byteCount),
                    AllocatorImpl.Stream.Handle).ThrowOnError();
            }
            else
            {
                // Cross-GPU copy. Direct device-to-device (cuMemcpyDtoD, and even
                // cuMemcpyPeer) requires the two devices to be peer-accessible.
                // On GPUs without P2P — virtualized vGPU profiles (A16-16Q) or
                // consumer/workstation cards without NVLink — that raises CUDA
                // error 700 (illegal memory access) or silently transfers wrong
                // data. Use a direct peer copy only when the devices can access
                // each other; otherwise stage explicitly through host memory,
                // which works on every topology.
                src.SynchronizeDeviceWork();
                if (CanAccessPeer(src.AllocatorImpl.DeviceId, AllocatorImpl.DeviceId))
                {
                    AllocatorImpl.Context.MakeCurrent();
                    CudaDriverApi.cuMemcpyPeerAsync(
                        dst, AllocatorImpl.Context.Handle,
                        source, src.AllocatorImpl.Context.Handle,
                        new UIntPtr((ulong)byteCount),
                        AllocatorImpl.Stream.Handle).ThrowOnError();
                    // The copy runs on OUR stream but reads the SOURCE device's
                    // buffer, and nothing orders the source stream against it:
                    // the caller may dispose the source tensor immediately, its
                    // buffer goes back to the pool, and the source rank's next
                    // kernel writes it WHILE the peer DMA is still reading — at
                    // tensor-parallel prefill sizes (MBs in flight) that
                    // corrupted most of the transfer (measured ~96% of bytes on
                    // 2x RTX 2000 Ada; the repeated-token TP garbage). Block
                    // until the copy completes, matching the synchronous
                    // host-staged fallback below.
                    AllocatorImpl.Stream.Synchronize();
                }
                else
                {
                    byte[] stage = new byte[byteCount];
                    unsafe
                    {
                        fixed (byte* stagePtr = stage)
                        {
                            src.AllocatorImpl.Context.MakeCurrent();
                            CudaDriverApi.cuMemcpyDtoH((IntPtr)stagePtr, source, new UIntPtr((ulong)byteCount)).ThrowOnError();
                            AllocatorImpl.Context.MakeCurrent();
                            CudaDriverApi.cuMemcpyHtoD(dst, (IntPtr)stagePtr, new UIntPtr((ulong)byteCount)).ThrowOnError();
                        }
                    }
                }
            }

            MarkDeviceModified();
        }

        /// <summary>
        /// Device-to-device copy of <paramref name="rows"/> rows of
        /// <paramref name="innerBytes"/> contiguous bytes each, with independent
        /// source/destination row pitches, in a SINGLE strided kernel launch.
        /// Replaces the per-row <c>cuMemcpyDtoDAsync</c> loop the strided tensor
        /// copy used to issue (one driver submission per row — tens of thousands
        /// per prefill forward on WDDM). Same allocator only.
        /// </summary>
        internal bool TryCopyDeviceFrom2D(
            CudaStorage src,
            long destByteOffset, long srcByteOffset,
            long rows, long innerBytes,
            long destPitchBytes, long srcPitchBytes)
        {
            if (src == null || !ReferenceEquals(AllocatorImpl, src.AllocatorImpl))
                return false;
            var kernels = AllocatorImpl.Kernels;
            if (kernels == null)
                return false;
            if (rows <= 0 || innerBytes <= 0)
                return true;

            // Bounds: the last row's inner span must stay inside both buffers.
            long srcLast = checked(srcByteOffset + (rows - 1) * srcPitchBytes + innerBytes);
            long dstLast = checked(destByteOffset + (rows - 1) * destPitchBytes + innerBytes);
            if (srcByteOffset < 0 || destByteOffset < 0 || srcLast > src.ByteLength || dstLast > ByteLength)
                return false;

            src.EnsureDeviceCurrent();
            // Pitched rows write part of this storage: its host writes reach the device first (CopyDeviceFrom's rule).
            EnsureDeviceCurrent();
            AllocatorImpl.Context.MakeCurrent();
            IntPtr dst = AddBytes(deviceBuffer, destByteOffset);
            IntPtr source = AddBytes(src.deviceBuffer, srcByteOffset);
            kernels.LaunchCopy2DBytes(
                source, dst, rows, innerBytes, srcPitchBytes, destPitchBytes,
                AllocatorImpl.Stream.Handle);
            MarkDeviceModified();
            return true;
        }

        /// <summary>
        /// <see cref="TryCopyDeviceFrom2D"/> for F32 rows of a few elements where one side's rows are dense: one thread an
        /// element (the per-head cache kernels with a head a row: ts_gather_circular_head_first_f32 reads strided rows into dense
        /// ones, ts_copy_head_first_to_cache_f32 writes dense rows into strided ones; neither wraps here). The pitched-copy kernel
        /// gives every row a block of 256 threads: a recurrent conv window's columns of every channel (GLM-5.3 Flash's 24,576
        /// rows of 12 bytes, twice a KDA layer a decode step) took 56 us a copy on an A40, against 18 for the driver's pitched copy
        /// and ~3 for this (design §7.7). False (the caller's other copies run) for other operands: another allocator, element
        /// offsets or pitches not whole floats, both sides strided, more than <see cref="int.MaxValue"/> elements.
        /// </summary>
        internal bool TryCopyDeviceFromNarrowRowsF32(
            CudaStorage src,
            long destByteOffset, long srcByteOffset,
            long rows, long innerBytes,
            long destPitchBytes, long srcPitchBytes)
        {
            if (src == null || !ReferenceEquals(AllocatorImpl, src.AllocatorImpl))
                return false;
            var kernels = AllocatorImpl.Kernels;
            if (kernels == null || rows <= 0 || innerBytes <= 0)
                return false;
            if (((innerBytes | destPitchBytes | srcPitchBytes | destByteOffset | srcByteOffset) & 3) != 0
                || destPitchBytes < innerBytes || srcPitchBytes < innerBytes)
                return false;
            bool denseDest = destPitchBytes == innerBytes, denseSrc = srcPitchBytes == innerBytes;
            if (!denseDest && !denseSrc)
                return false;
            long inner = innerBytes / sizeof(float), pitch = (denseDest ? srcPitchBytes : destPitchBytes) / sizeof(float);
            if (rows * inner > int.MaxValue || pitch > int.MaxValue)
                return false;
            long srcLast = checked(srcByteOffset + (rows - 1) * srcPitchBytes + innerBytes);
            long dstLast = checked(destByteOffset + (rows - 1) * destPitchBytes + innerBytes);
            if (srcByteOffset < 0 || destByteOffset < 0 || srcLast > src.ByteLength || dstLast > ByteLength)
                return false;

            src.EnsureDeviceCurrent();
            EnsureDeviceCurrent();   // a partial write as well (CopyDeviceFrom's rule)
            AllocatorImpl.Context.MakeCurrent();
            IntPtr dst = AddBytes(deviceBuffer, destByteOffset), source = AddBytes(src.deviceBuffer, srcByteOffset);
            if (denseDest)
                kernels.LaunchGatherCircularHeadFirstF32(source, dst, (int)rows, (int)inner, 1, 0, (int)pitch, AllocatorImpl.Stream.Handle);
            else
                kernels.LaunchCopyHeadFirstToCacheF32(source, dst, (int)rows, (int)inner, 1, 0, (int)pitch, 0, AllocatorImpl.Stream.Handle);
            MarkDeviceModified();
            return true;
        }

        /// <summary><see cref="TryCopyDeviceFrom2D"/> over <paramref name="n0"/> x <paramref name="n1"/> groups of rows,
        /// each level with its own byte pitches, in one kernel launch. Same allocator only; non-negative pitches.</summary>
        internal bool TryCopyDeviceFrom4D(
            CudaStorage src,
            long destByteOffset, long srcByteOffset,
            long n0, long n1, long rows, long innerBytes,
            long destPitch0, long srcPitch0, long destPitch1, long srcPitch1,
            long destPitchBytes, long srcPitchBytes)
        {
            if (src == null || !ReferenceEquals(AllocatorImpl, src.AllocatorImpl))
                return false;
            var kernels = AllocatorImpl.Kernels;
            if (kernels == null)
                return false;
            if (n0 <= 0 || n1 <= 0 || rows <= 0 || innerBytes <= 0)
                return true;
            if (destPitch0 < 0 || srcPitch0 < 0 || destPitch1 < 0 || srcPitch1 < 0 || destPitchBytes < 0 || srcPitchBytes < 0)
                return false;

            // Bounds: the last group's last row's inner span must stay inside both buffers.
            long srcLast = checked(srcByteOffset + (n0 - 1) * srcPitch0 + (n1 - 1) * srcPitch1 + (rows - 1) * srcPitchBytes + innerBytes);
            long dstLast = checked(destByteOffset + (n0 - 1) * destPitch0 + (n1 - 1) * destPitch1 + (rows - 1) * destPitchBytes + innerBytes);
            if (srcByteOffset < 0 || destByteOffset < 0 || srcLast > src.ByteLength || dstLast > ByteLength)
                return false;

            src.EnsureDeviceCurrent();
            EnsureDeviceCurrent();   // a partial write as well (CopyDeviceFrom's rule)
            AllocatorImpl.Context.MakeCurrent();
            kernels.LaunchCopy4DBytes(
                AddBytes(src.deviceBuffer, srcByteOffset), AddBytes(deviceBuffer, destByteOffset),
                n0, n1, rows, innerBytes, srcPitch0, destPitch0, srcPitch1, destPitch1, srcPitchBytes, destPitchBytes,
                AllocatorImpl.Stream.Handle);
            MarkDeviceModified();
            return true;
        }

        internal void SynchronizeDeviceWork()
        {
            ThrowIfDisposed();
            AllocatorImpl.Context.MakeCurrent();
            AllocatorImpl.Stream.Synchronize();
        }

        public override int[] GetElementsAsInt(long index, int length)
        {
            SyncHostFromDevice();
            if (ElementType != DType.Int32)
                throw new NotSupportedException("Element type " + ElementType + " not supported");

            ValidateElementRange(index, length);
            int[] array = new int[length];
            int* source = (int*)HostPtrAtElementUnchecked(index).ToPointer();
            for (int i = 0; i < length; i++)
                array[i] = source[i];

            return array;
        }

        public override void SetElementsAsInt(long index, int[] value)
        {
            if (value == null)
                throw new ArgumentNullException(nameof(value));
            if (ElementType != DType.Int32)
                throw new NotSupportedException("Element type " + ElementType + " not supported");

            ValidateElementRange(index, value.Length);
            EnsureHostBuffer();
            int* target = (int*)HostPtrAtElementUnchecked(index).ToPointer();
            for (int i = 0; i < value.Length; i++)
                target[i] = value[i];

            hostDirty = true;
            deviceDirty = false;
        }

        public override float GetElementAsFloat(long index)
        {
            SyncHostFromDevice();
            ValidateElementRange(index, 1);

            return ElementType switch
            {
                DType.Float32 => ((float*)hostBuffer.ToPointer())[index],
                DType.Float64 => (float)((double*)hostBuffer.ToPointer())[index],
                DType.Int32 => ((int*)hostBuffer.ToPointer())[index],
                DType.UInt8 => ((byte*)hostBuffer.ToPointer())[index],
                DType.Float16 => (float)BitConverter.UInt16BitsToHalf(((ushort*)hostBuffer.ToPointer())[index]),
                _ => throw new NotSupportedException("Element type " + ElementType + " not supported"),
            };
        }

        public override float[] GetElementsAsFloat(long index, int length)
        {
            SyncHostFromDevice();
            if (ElementType != DType.Float32)
                throw new NotSupportedException("Element type " + ElementType + " not supported");

            ValidateElementRange(index, length);
            float[] array = new float[length];
            float* source = (float*)HostPtrAtElementUnchecked(index).ToPointer();
            for (int i = 0; i < length; i++)
                array[i] = source[i];

            return array;
        }

        public override void SetElementAsFloat(long index, float value)
        {
            ValidateElementRange(index, 1);
            EnsureHostBuffer();
            switch (ElementType)
            {
                case DType.Float32:
                    ((float*)hostBuffer.ToPointer())[index] = value;
                    break;
                case DType.Float64:
                    ((double*)hostBuffer.ToPointer())[index] = value;
                    break;
                case DType.Int32:
                    ((int*)hostBuffer.ToPointer())[index] = (int)value;
                    break;
                case DType.UInt8:
                    ((byte*)hostBuffer.ToPointer())[index] = (byte)value;
                    break;
                case DType.Float16:
                    ((ushort*)hostBuffer.ToPointer())[index] = BitConverter.HalfToUInt16Bits((System.Half)value);
                    break;
                default:
                    throw new NotSupportedException("Element type " + ElementType + " not supported");
            }

            hostDirty = true;
            deviceDirty = false;
        }

        public override void SetElementsAsFloat(long index, float[] value)
        {
            if (value == null)
                throw new ArgumentNullException(nameof(value));
            if (ElementType != DType.Float32)
                throw new NotSupportedException("Element type " + ElementType + " not supported");

            ValidateElementRange(index, value.Length);
            EnsureHostBuffer();
            // A block copy, not a per-element loop that first runs as tier-0 code.
            value.AsSpan().CopyTo(new Span<float>(HostPtrAtElementUnchecked(index).ToPointer(), value.Length));

            hostDirty = true;
            deviceDirty = false;
        }

        public override void SetElementsAsHalf(long index, half[] value)
        {
            throw new NotSupportedException("CUDA storage currently supports TensorSharp Float32/Float64/Int32/UInt8 host access.");
        }

        /// <summary>The elements written to the host mirror and, on the allocator's stream after its earlier work, to the device
        /// copy, when both copies are current: the storage stays current, so its next device use uploads nothing. Otherwise
        /// (a pending host write or device write, or no mirror yet) as <see cref="SetElementsAsFloat"/>.</summary>
        public override void PatchElementsAsFloat(long index, float[] value)
        {
            if (value == null)
                throw new ArgumentNullException(nameof(value));
            if (ElementType != DType.Float32)
                throw new NotSupportedException("Element type " + ElementType + " not supported");
            ValidateElementRange(index, value.Length);
            lock (sync)
            {
                if (hostDirty || deviceDirty || hostBuffer == IntPtr.Zero || value.Length == 0)
                {
                    SetElementsAsFloat(index, value);
                    return;
                }
                IntPtr host = HostPtrAtElementUnchecked(index);
                value.AsSpan().CopyTo(new Span<float>(host.ToPointer(), value.Length));
                CudaGraphCapture.OnCapturedHostUpload(AllocatorImpl, (long)value.Length * sizeof(float));
                AllocatorImpl.Context.MakeCurrent();
                // From the mirror, which keeps these bytes until a later write of the same elements (a later copy then); large
                // patches through the allocator's page-locked ring (CudaUploadStaging).
                long bytes = (long)value.Length * sizeof(float);
                if (bytes < CudaUploadStaging.MinBytes
                    || !AllocatorImpl.UploadStaging.TryUpload(DevicePtrAtElement(index), host, bytes, AllocatorImpl.Stream.Handle))
                    CudaDriverApi.cuMemcpyHtoDAsync(DevicePtrAtElement(index), host, new UIntPtr((ulong)bytes),
                        AllocatorImpl.Stream.Handle).ThrowOnError();
            }
        }

        public override void CopyToStorage(long storageIndex, IntPtr src, long byteCount)
        {
            if (src == IntPtr.Zero && byteCount > 0)
                throw new ArgumentNullException(nameof(src));

            ValidateByteRange(storageIndex, byteCount);
            EnsureHostBuffer();
            Buffer.MemoryCopy(src.ToPointer(), HostPtrAtElementUnchecked(storageIndex).ToPointer(), byteCount, byteCount);
            hostDirty = true;
            deviceDirty = false;
        }

        public override void CopyFromStorage(IntPtr dst, long storageIndex, long byteCount)
        {
            if (dst == IntPtr.Zero && byteCount > 0)
                throw new ArgumentNullException(nameof(dst));

            SyncHostFromDevice();
            ValidateByteRange(storageIndex, byteCount);
            Buffer.MemoryCopy(HostPtrAtElementUnchecked(storageIndex).ToPointer(), dst.ToPointer(), byteCount, byteCount);
        }

        private IntPtr HostPtrAtElementUnchecked(long index)
        {
            EnsureHostBuffer();
            return AddBytes(hostBuffer, checked(index * ElementType.Size()));
        }

        private void EnsureHostBuffer()
        {
            if (hostBuffer != IntPtr.Zero)
                return;

            long allocationSize = Math.Max(ByteLength, 1);
            hostBuffer = (IntPtr)NativeMemory.AlignedAlloc((nuint)allocationSize, 64);
            if (hostBuffer == IntPtr.Zero)
                throw new OutOfMemoryException($"Failed to allocate {allocationSize} bytes of CUDA host mirror memory.");
        }

        private static IntPtr AddBytes(IntPtr pointer, long byteOffset)
        {
            return new IntPtr(pointer.ToInt64() + byteOffset);
        }

        private void ValidateElementRange(long index, long length)
        {
            if (index < 0 || length < 0 || index + length > ElementCount)
                throw new ArgumentOutOfRangeException(nameof(index));
        }

        private void ValidateByteRange(long storageIndex, long byteCount)
        {
            long byteOffset = checked(storageIndex * ElementType.Size());
            if (storageIndex < 0 || byteCount < 0 || byteOffset + byteCount > ByteLength)
                throw new ArgumentOutOfRangeException(nameof(storageIndex));
        }

        private void ThrowIfDisposed()
        {
            if (deviceBuffer == IntPtr.Zero)
                throw new ObjectDisposedException(nameof(CudaStorage));
        }
    }
}
