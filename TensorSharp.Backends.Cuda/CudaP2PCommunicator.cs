using System;
using System.Collections.Generic;
using TensorSharp.Cuda.Interop;

namespace TensorSharp.Cuda
{
    /// <summary>
    /// Multi-GPU collective operations using CUDA peer-to-peer memory access.
    /// Works on any platform with CUDA (Windows, Linux) without requiring NCCL.
    ///
    /// AllReduce where every rank has the kernels: ordered on the devices, without the host waiting for any of them. Each
    /// rank's stream records that its partial is ready and waits for its peers'; every rank then sums all the partials in
    /// rank order ((p0 + p1) + p2 ...: the same additions on every rank, so every rank holds the same bits, the ones the
    /// reduce-to-zero below makes) into its own scratch; once every rank has read the others' partials (a second event a
    /// rank), each copies its sum over its partial. A rank reads a peer's partial in place over the peer mapping where the
    /// pair passed the self-test below (a peer copy and a kernel reading the peer's memory); a pair without verified peer
    /// access (no peer hardware, a peer self-test that failed, TENSORSHARP_TP_DISABLE_P2P=1) stages through pinned host
    /// memory on the devices' streams instead: the owner copies its partial into its pinned host buffer before it records
    /// that the partial is ready, and the reader copies that into device memory before it adds it. The host only enqueues
    /// either way: a tensor-parallel step's ops keep flowing to the devices across its reductions, and a decode step that
    /// reduces can be recorded as one CUDA graph over the ranks (RankedDecodeCapture) with or without peer access, where
    /// the reduce-to-zero waited for every device three times a reduction and no recording could hold it.
    ///
    /// Otherwise (no kernels, or a test asking for it) reduce-to-zero + broadcast:
    ///   1. Each non-zero GPU copies its partial to GPU 0's staging buffer
    ///   2. GPU 0 accumulates: buffer[0] += staging (via elementwise-add kernel)
    ///   3. GPU 0 broadcasts the reduced result to all other GPUs
    /// with the host waiting for every device before and after.
    /// </summary>
    internal sealed class CudaP2PCommunicator : IDisposable
    {
        private readonly CudaAllocator[] _allocators;
        private readonly int _worldSize;
        private readonly bool[] _p2pEnabled;

        // Staging buffer on GPU 0 for accumulation during AllReduce.
        private IntPtr _stagingBuffer;
        private long _stagingBufferBytes;

        // The device-ordered AllReduce: each rank's "partial ready" and "peers read" events and its sum's scratch.
        private readonly bool _deviceOrdered;
        private readonly IntPtr[] _ready, _summed, _scratch;
        private readonly long[] _scratchBytes;

        // The device-ordered AllReduce's pairs without peer reads: each rank's partial in pinned host memory (written on its
        // own stream), and the device buffer a rank copies a peer's partial into before adding it.
        private readonly IntPtr[] _hostPartial, _landing;
        private readonly long[] _hostPartialBytes, _landingBytes;

        /// <summary>Tests: reduce through the host-synchronized reduce-to-zero even where peers read each other.</summary>
        internal bool HostSynchronizedForTests { get; set; }

        /// <summary>Whether AllReduce runs ordered on the devices (every rank has the kernels; a pair without peer reads
        /// stages through pinned host memory on the devices' streams).</summary>
        internal bool DeviceOrdered => _deviceOrdered && !HostSynchronizedForTests;

        /// <summary>Whether every pair of ranks reads the other's partial in place over a verified peer mapping (nothing staged
        /// in host memory on the device-ordered path).</summary>
        internal bool ReadsPeersInPlace
        {
            get
            {
                for (int i = 0; i < _worldSize; i++)
                    for (int j = 0; j < _worldSize; j++)
                        if (!ReadsInPlace(i, j)) return false;
                return true;
            }
        }

        // Where each AllReduce's path and traffic are counted (the owning group's counters; null counts nothing).
        private readonly CollectiveCounters _counters;

        public CudaP2PCommunicator(CudaAllocator[] allocators, CollectiveCounters counters = null)
            : this(RequireGroup(allocators), EnablePeerAccess(allocators), counters, subset: false)
        {
        }

        private static CudaAllocator[] RequireGroup(CudaAllocator[] allocators)
        {
            ArgumentNullException.ThrowIfNull(allocators);
            if (allocators.Length < 2)
                throw new ArgumentException("P2P communicator requires at least 2 GPUs.", nameof(allocators));
            return allocators;
        }

        /// <summary>
        /// A communicator over <paramref name="allocators"/> whose peer table <paramref name="p2pEnabled"/> is already
        /// known: freshly enabled and self-tested for a group, or a parent's entries for its subset. It derives the
        /// device-ordered path from the table and creates the events that path needs.
        /// </summary>
        private CudaP2PCommunicator(CudaAllocator[] allocators, bool[] p2pEnabled, CollectiveCounters counters, bool subset)
        {
            _allocators = allocators;
            _worldSize = allocators.Length;
            _counters = counters;
            _p2pEnabled = p2pEnabled;
            _deviceOrdered = Array.TrueForAll(allocators, a => a.Kernels != null);
            _ready = new IntPtr[_worldSize];
            _summed = new IntPtr[_worldSize];
            _scratch = new IntPtr[_worldSize];
            _scratchBytes = new long[_worldSize];
            _hostPartial = new IntPtr[_worldSize];
            _landing = new IntPtr[_worldSize];
            _hostPartialBytes = new long[_worldSize];
            _landingBytes = new long[_worldSize];
            if (!_deviceOrdered) return;
            const uint disableTiming = 0x2;   // CU_EVENT_DISABLE_TIMING
            for (int r = 0; r < _worldSize; r++)
            {
                allocators[r].Context.MakeCurrent();
                CudaDriverApi.cuEventCreate(out _ready[r], disableTiming).ThrowOnError();
                CudaDriverApi.cuEventCreate(out _summed[r], disableTiming).ThrowOnError();
            }
            if (!subset)
                Console.WriteLine($"  TP: AllReduce ordered on the {_worldSize} devices ("
                    + (ReadsPeersInPlace ? "peer reads" : "pairs without peer access staged through pinned host memory")
                    + ", no host synchronization).");
        }

        /// <summary>
        /// A communicator over this one's ranks [<paramref name="firstRank"/>, <paramref name="firstRank"/> +
        /// <paramref name="degree"/>), for a pipeline stage's subgroup. It shares the allocators (it never disposes them)
        /// and copies the stage's pairs out of this communicator's peer table. Peer access was enabled and self-tested for
        /// every pair when this communicator was built, and a demoted pair stays demoted here. The subset reduces in device
        /// order as the group does, its pairs with verified peer reads reading in place and the others staging through
        /// pinned host memory. It owns its own events, scratch and staging buffers, so two stages' reductions never share or
        /// wait for each other's.
        /// </summary>
        public CudaP2PCommunicator CreateSubset(int firstRank, int degree, CollectiveCounters counters)
        {
            if (degree < 2 || firstRank < 0 || firstRank > _worldSize - degree)
                throw new ArgumentOutOfRangeException(nameof(firstRank),
                    $"Ranks [{firstRank}, {firstRank + degree}) are not a run of at least 2 of the {_worldSize} ranks.");
            var table = new bool[degree * degree];
            for (int i = 0; i < degree; i++)
                for (int j = 0; j < degree; j++)
                    table[i * degree + j] = _p2pEnabled[(firstRank + i) * _worldSize + firstRank + j];
            return new CudaP2PCommunicator(_allocators.AsSpan(firstRank, degree).ToArray(), table, counters, subset: true);
        }

        public int WorldSize => _worldSize;

        // Device pointer to a tensor's storage. NOTE: Storage.PtrAtElement returns
        // a HOST pointer and marks the storage host-dirty (it's the "raw host write"
        // checkout), so it must NOT be used for device-to-device / peer copies —
        // doing so passes a host address where CUDA expects a device address
        // (CUDA_ERROR_INVALID_VALUE) and corrupts the tensor's dirty state,
        // clobbering the reduced result on the next EnsureDeviceCurrent.
        private static IntPtr DevicePtr(Tensor t) => ((CudaStorage)t.Storage).DevicePtrAtElement(0);

        private static bool[] EnablePeerAccess(CudaAllocator[] allocators)
        {
            int n = allocators.Length;
            var enabled = new bool[n * n];

            // TENSORSHARP_TP_DISABLE_P2P=1 → leave every pair disabled so all
            // cross-GPU transfers stage through host memory, matching the
            // behaviour of no-peer hardware (A16 vGPU, consumer cards) exactly.
            if (CudaStorage.DisableP2P)
            {
                Console.WriteLine("  TP: P2P disabled by TENSORSHARP_TP_DISABLE_P2P; all cross-GPU transfers use host staging.");
                return enabled;
            }

            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    if (i == j) continue;

                    allocators[i].Context.MakeCurrent();
                    CudaDriverApi.cuDeviceCanAccessPeer(out int canAccess,
                        allocators[i].DeviceId, allocators[j].DeviceId).ThrowOnError();

                    if (canAccess == 1)
                    {
                        // cuCtxEnablePeerAccess returns CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
                        // (704) if already enabled — treat that as success.
                        int result = CudaDriverApi.cuCtxEnablePeerAccess(allocators[j].Context.Handle, 0);
                        if (result == 0 || result == 704)
                            enabled[i * n + j] = true;
                        else
                            result.ThrowOnError();
                    }
                }
            }

            // Verify that P2P DMA actually round-trips correctly. Some platforms
            // (L4 behind certain PCIe switches, IOMMU-enabled hosts, constrained
            // BAR1) report canAccessPeer=1 and accept cuCtxEnablePeerAccess, yet
            // cuMemcpyPeerAsync silently transfers corrupt data. Write a known
            // pattern on GPU i, peer-copy to GPU j, read back and compare.
            // Failed pairs are demoted to host-staged transfers permanently.
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    if (i == j || !enabled[i * n + j]) continue;

                    if (!VerifyP2PRoundTrip(allocators, i, j))
                    {
                        Console.WriteLine(
                            $"  TP: P2P DMA self-test FAILED for GPU {i} → GPU {j} " +
                            $"(cuDeviceCanAccessPeer=1 but data is corrupt). " +
                            $"Falling back to host-staged transfers for this pair.");
                        // Demote BOTH directions. A pair whose DMA is corrupt one
                        // way is not trustworthy the other way either, and
                        // CudaStorage.MarkPeerAccessFailed (used by every ordinary
                        // cross-GPU tensor copy) already demotes the pair
                        // symmetrically — leaving this table asymmetric would let a
                        // collective peer-copy over a link that every other code
                        // path has already given up on.
                        enabled[i * n + j] = false;
                        enabled[j * n + i] = false;
                        CudaStorage.MarkPeerAccessFailed(
                            allocators[i].DeviceId, allocators[j].DeviceId);
                        // The contexts are the devices' primary ones, which ggml's CUDA backend shares: left
                        // enabled, its cross-device copies in this process kept using the broken mapping
                        // (MuseSpark's ggml_cuda layer split went wrong once a group had enabled it).
                        allocators[i].Context.MakeCurrent();
                        CudaDriverApi.cuCtxDisablePeerAccess(allocators[j].Context.Handle);
                        allocators[j].Context.MakeCurrent();
                        CudaDriverApi.cuCtxDisablePeerAccess(allocators[i].Context.Handle);
                    }
                }
            }

            return enabled;
        }

        /// <summary>
        /// Allocate a small buffer on GPU <paramref name="src"/>, fill it with a
        /// known pattern, peer-copy it to GPU <paramref name="dst"/>, read the
        /// result back to the host and verify every byte. Returns false when the
        /// round-trip corrupts data — the exact failure mode seen on some L4
        /// PCIe topologies where the driver reports P2P as available but the
        /// platform silently breaks the DMA.
        /// </summary>
        internal static unsafe bool VerifyP2PRoundTrip(CudaAllocator[] allocators, int src, int dst)
        {
            const int testBytes = 4096;
            IntPtr srcBuf = IntPtr.Zero;
            IntPtr dstBuf = IntPtr.Zero;

            try
            {
                // Allocate on source GPU and write a recognisable pattern.
                allocators[src].Context.MakeCurrent();
                CudaDriverApi.cuMemAlloc(out srcBuf, new UIntPtr(testBytes)).ThrowOnError();

                var pattern = new byte[testBytes];
                for (int k = 0; k < testBytes; k++)
                    pattern[k] = (byte)((k * 7 + src * 31 + dst * 17) & 0xFF);

                fixed (byte* p = pattern)
                    CudaDriverApi.cuMemcpyHtoD(srcBuf, (IntPtr)p, new UIntPtr(testBytes)).ThrowOnError();

                // Allocate on destination GPU (zero-fill so a failed copy is visible).
                allocators[dst].Context.MakeCurrent();
                CudaDriverApi.cuMemAlloc(out dstBuf, new UIntPtr(testBytes)).ThrowOnError();
                CudaDriverApi.cuMemsetD8(dstBuf, 0, new UIntPtr(testBytes)).ThrowOnError();

                // Peer copy: src GPU → dst GPU, enqueued on dst's stream.
                CudaDriverApi.cuMemcpyPeerAsync(
                    dstBuf, allocators[dst].Context.Handle,
                    srcBuf, allocators[src].Context.Handle,
                    new UIntPtr(testBytes),
                    allocators[dst].Stream.Handle).ThrowOnError();

                allocators[dst].Stream.Synchronize();

                // Read back and compare.
                var readback = new byte[testBytes];
                fixed (byte* r = readback)
                    CudaDriverApi.cuMemcpyDtoH((IntPtr)r, dstBuf, new UIntPtr(testBytes)).ThrowOnError();

                for (int k = 0; k < testBytes; k++)
                {
                    if (readback[k] != pattern[k])
                        return false;
                }

                return KernelReadsPeer(allocators, src, dst, srcBuf, dstBuf, testBytes / sizeof(float));
            }
            catch
            {
                // Any CUDA error during the self-test → treat P2P as broken.
                return false;
            }
            finally
            {
                if (srcBuf != IntPtr.Zero)
                {
                    allocators[src].Context.MakeCurrent();
                    CudaDriverApi.cuMemFree(srcBuf);
                }
                if (dstBuf != IntPtr.Zero)
                {
                    allocators[dst].Context.MakeCurrent();
                    CudaDriverApi.cuMemFree(dstBuf);
                }
            }
        }

        /// <summary>
        /// A kernel on <paramref name="dst"/> reading <paramref name="src"/>'s memory through the peer mapping
        /// (SM loads, not the copy engine) sees what is there: <paramref name="dstBuf"/> + <paramref name="srcBuf"/>
        /// into <paramref name="dstBuf"/>, which holds a copy of <paramref name="srcBuf"/>, must double every value.
        /// A virtualized PCIe switch can grant peer access while dropping peer traffic: on a 2x A40 VM (PXB) these
        /// loads read NaN every time and peer copies lost whole buffers in a third of runs (fresh buffers, first use),
        /// which the copy test above passes. True without the kernels (nothing to run).
        /// </summary>
        private static unsafe bool KernelReadsPeer(CudaAllocator[] allocators, int src, int dst, IntPtr srcBuf, IntPtr dstBuf, int floats)
        {
            CudaKernels kernels = allocators[dst].Kernels;
            if (kernels == null)
                return true;
            var values = new float[floats];
            for (int k = 0; k < floats; k++)
                values[k] = (k % 251) * 0.25f + src + 1;
            allocators[src].Context.MakeCurrent();
            fixed (float* v = values)
                CudaDriverApi.cuMemcpyHtoD(srcBuf, (IntPtr)v, new UIntPtr((ulong)floats * sizeof(float))).ThrowOnError();
            allocators[dst].Context.MakeCurrent();
            fixed (float* v = values)
                CudaDriverApi.cuMemcpyHtoD(dstBuf, (IntPtr)v, new UIntPtr((ulong)floats * sizeof(float))).ThrowOnError();
            kernels.LaunchBinaryF32(dstBuf, srcBuf, dstBuf, floats, 0, allocators[dst].Stream.Handle);   // op 0: add
            allocators[dst].Stream.Synchronize();
            var readback = new float[floats];
            fixed (float* r = readback)
                CudaDriverApi.cuMemcpyDtoH((IntPtr)r, dstBuf, new UIntPtr((ulong)floats * sizeof(float))).ThrowOnError();
            for (int k = 0; k < floats; k++)
                if (readback[k] != 2 * values[k])
                    return false;
            return true;
        }

        /// <summary>
        /// True when a peer DMA moving data FROM GPU <paramref name="from"/> TO GPU
        /// <paramref name="to"/> is known good. Matches the direction convention of
        /// <see cref="VerifyP2PRoundTrip"/> (which writes on <c>src</c> and reads
        /// back on <c>dst</c>) and of <see cref="CudaStorage.CopyDeviceFrom"/>.
        /// Callers must pass the direction the BYTES travel, not the direction of
        /// the context that happens to enqueue the copy.
        /// </summary>
        private bool CanAccessPeer(int from, int to) => _p2pEnabled[from * _worldSize + to];

        /// <summary>Whether rank <paramref name="reader"/>'s kernels read rank <paramref name="owner"/>'s partial where it lies
        /// (its own, or a peer's over a pair verified both ways); otherwise the device-ordered sum stages it through pinned
        /// host memory.</summary>
        private bool ReadsInPlace(int reader, int owner) => reader == owner || (CanAccessPeer(owner, reader) && CanAccessPeer(reader, owner));

        /// <summary>Whether some rank reads rank <paramref name="owner"/>'s partial through pinned host memory.</summary>
        private bool StagedThroughHost(int owner)
        {
            for (int r = 0; r < _worldSize; r++)
                if (!ReadsInPlace(r, owner)) return true;
            return false;
        }

        private void EnsureStagingBuffer(long requiredBytes)
        {
            if (_stagingBufferBytes >= requiredBytes)
                return;

            if (_stagingBuffer != IntPtr.Zero)
            {
                _allocators[0].Context.MakeCurrent();
                CudaDriverApi.cuMemFree(_stagingBuffer);
            }

            _allocators[0].Context.MakeCurrent();
            CudaDriverApi.cuMemAlloc(out _stagingBuffer, new UIntPtr((ulong)requiredBytes)).ThrowOnError();
            _stagingBufferBytes = requiredBytes;
        }

        /// <summary>
        /// In-place AllReduce (sum) across all GPUs. After this call, every
        /// tensor in <paramref name="tensors"/> holds the element-wise sum of
        /// all input values. tensors[i] must reside on GPU i.
        /// </summary>
        public void AllReduce(Tensor[] tensors)
        {
            if (tensors == null || tensors.Length != _worldSize)
                throw new ArgumentException($"Expected {_worldSize} tensors, got {tensors?.Length ?? 0}.");

            long byteCount = tensors[0].Storage.ByteLength;
            int elementCount = (int)tensors[0].Storage.ElementCount;

            // Flush any pending HOST writes to the device before we read the raw
            // device pointers below. A partial that was accumulated host-side (any
            // GetFloatPtr/PtrAtElement checkout marks the storage host-dirty) still
            // has a STALE device buffer until this runs, and we would reduce the
            // stale contents. Mirrors CudaStorage.CopyDeviceFrom, which does the
            // same before a cross-device copy. The upload is enqueued on the rank's
            // stream, ahead of the reduction on either path.
            for (int i = 0; i < _worldSize; i++)
                ((CudaStorage)tensors[i].Storage).EnsureDeviceCurrent();

            if (DeviceOrdered)
            {
                // Counted there (the upload of a partial written on the host, EnsureDeviceCurrent above, is not: it belongs to
                // whatever wrote the partial).
                AllReduceOnDevices(tensors, byteCount, elementCount);
                return;
            }

            // Bytes a pair without peer access stages through host memory (AllReduceViaHost / BroadcastViaHost).
            long hostBytes = 0;

            // Synchronize all GPUs to ensure partial results are complete
            // (this also flushes the async HtoD uploads issued just above).
            for (int i = 0; i < _worldSize; i++)
                _allocators[i].Synchronize();

            // Phase 1: Reduce to GPU 0.
            _allocators[0].Context.MakeCurrent();
            for (int i = 1; i < _worldSize; i++)
            {
                IntPtr srcPtr = DevicePtr(tensors[i]);
                IntPtr dstPtr = DevicePtr(tensors[0]);

                // The bytes travel FROM GPU i TO GPU 0, so that is the direction to
                // vet. This used to ask CanAccessPeer(0, i) — the opposite link.
                // On a host where only one direction of a pair is corrupt (the
                // self-test above flags exactly that) the reduce then ran its
                // cuMemcpyPeerAsync over the known-bad direction while consulting
                // the healthy one, silently summing garbage into rank 0 on every
                // row-parallel layer.
                if (CanAccessPeer(i, 0) && _allocators[0].Kernels != null)
                {
                    // P2P copy: GPU i → GPU 0 staging, then add.
                    EnsureStagingBuffer(byteCount);
                    CudaDriverApi.cuMemcpyPeerAsync(
                        _stagingBuffer, _allocators[0].Context.Handle,
                        srcPtr, _allocators[i].Context.Handle,
                        new UIntPtr((ulong)byteCount),
                        _allocators[0].Stream.Handle).ThrowOnError();

                    _allocators[0].Kernels.LaunchBinaryF32(
                        dstPtr, _stagingBuffer, dstPtr,
                        elementCount, 0, // op=0 → Add
                        _allocators[0].Stream.Handle);
                }
                else
                {
                    // Fallback: stage through host memory.
                    hostBytes += AllReduceViaHost(0, i, tensors[0], tensors[i], elementCount, byteCount);
                }
            }

            _allocators[0].Synchronize();

            // Phase 2: Broadcast from GPU 0 to all other GPUs.
            IntPtr resultPtr = DevicePtr(tensors[0]);
            for (int i = 1; i < _worldSize; i++)
            {
                _allocators[i].Context.MakeCurrent();
                IntPtr dstPtr = DevicePtr(tensors[i]);

                // Bytes travel FROM GPU 0 TO GPU i here (the mirror image of the
                // reduce above), so vet that direction.
                if (CanAccessPeer(0, i))
                {
                    CudaDriverApi.cuMemcpyPeerAsync(
                        dstPtr, _allocators[i].Context.Handle,
                        resultPtr, _allocators[0].Context.Handle,
                        new UIntPtr((ulong)byteCount),
                        _allocators[i].Stream.Handle).ThrowOnError();
                }
                else
                {
                    hostBytes += BroadcastViaHost(0, i, tensors[0], tensors[i], byteCount);
                }
            }

            // Final sync so all GPUs have the reduced result.
            for (int i = 0; i < _worldSize; i++)
                _allocators[i].Synchronize();

            // The host waited for every device before the reduce, for rank 0 after it and for every device at the end.
            long waits = 2L * _worldSize + 1;
            if (hostBytes == 0)
                _counters?.RecordOnDevices(byteCount, waits);
            else
                _counters?.RecordThroughHost(byteCount, hostBytes, waits);

            // Every tensor's DEVICE buffer was just rewritten through raw pointers,
            // which bypasses the storage's dirty tracking. Without this the flags
            // still claim host and device agree (EnsureDeviceCurrent clears BOTH),
            // so the next SyncHostFromDevice short-circuits on !deviceDirty and
            // hands back the pre-AllReduce host contents — silently discarding the
            // reduced result. Mark device-authoritative so host reads re-fetch.
            for (int i = 0; i < _worldSize; i++)
                ((CudaStorage)tensors[i].Storage).MarkDeviceModified();
        }

        /// <summary>The device-ordered AllReduce (see the class summary): event waits between the ranks' streams, every rank
        /// summing every partial in rank order into its scratch (a peer's read in place, or copied in from the pinned host
        /// buffer its owner staged it in), then over its partial once its peers have read it.</summary>
        private void AllReduceOnDevices(Tensor[] tensors, long byteCount, int elementCount)
        {
            var pointers = new IntPtr[_worldSize];
            for (int r = 0; r < _worldSize; r++)
            {
                if (tensors[r].Storage.ByteLength != byteCount)
                    throw new ArgumentException($"AllReduce partials differ in size: rank {r} has {tensors[r].Storage.ByteLength} bytes, rank 0 {byteCount}.");
                pointers[r] = DevicePtr(tensors[r]);
            }
            var bytes = new UIntPtr((ulong)byteCount);
            long hostBytes = 0;
            // Every partial is ready on its own stream: copied into its pinned host buffer first where a rank reads it from there.
            for (int r = 0; r < _worldSize; r++)
            {
                CudaAllocator a = _allocators[r];
                a.Context.MakeCurrent();
                if (StagedThroughHost(r))
                {
                    CudaDriverApi.cuMemcpyDtoHAsync(HostPartial(r, byteCount), pointers[r], bytes, a.Stream.Handle).ThrowOnError();
                    hostBytes += byteCount;
                }
                CudaDriverApi.cuEventRecord(_ready[r], a.Stream.Handle).ThrowOnError();
            }
            // Each rank waits for its peers' partials and sums them all, in rank order, into its scratch.
            for (int r = 0; r < _worldSize; r++)
            {
                CudaAllocator a = _allocators[r];
                a.Context.MakeCurrent();
                IntPtr stream = a.Stream.Handle;
                for (int k = 0; k < _worldSize; k++)
                    if (k != r) CudaDriverApi.cuStreamWaitEvent(stream, _ready[k], 0).ThrowOnError();
                IntPtr scratch = Scratch(r, byteCount);
                // A partial this rank cannot read in place is copied in from its owner's host buffer: the first one into the
                // scratch the sum then accumulates in, every later one into the landing buffer (each copy queued after the
                // addition that read the one before it).
                IntPtr Operand(int k, IntPtr into)
                {
                    if (ReadsInPlace(r, k)) return pointers[k];
                    CudaDriverApi.cuMemcpyHtoDAsync(into, _hostPartial[k], bytes, stream).ThrowOnError();
                    hostBytes += byteCount;
                    return into;
                }
                IntPtr first = Operand(0, scratch);
                IntPtr landing = NeedsLanding(r) ? Landing(r, byteCount) : IntPtr.Zero;
                a.Kernels.LaunchBinaryF32(first, Operand(1, landing), scratch, elementCount, 0, stream);   // op 0: add
                for (int k = 2; k < _worldSize; k++)
                    a.Kernels.LaunchBinaryF32(scratch, Operand(k, landing), scratch, elementCount, 0, stream);
                CudaDriverApi.cuEventRecord(_summed[r], stream).ThrowOnError();
            }
            // Once every rank has read the others' partials, each writes its sum over its own (and its host buffer is free for
            // the next reduction, which its stream copies into only after this wait).
            for (int r = 0; r < _worldSize; r++)
            {
                CudaAllocator a = _allocators[r];
                a.Context.MakeCurrent();
                IntPtr stream = a.Stream.Handle;
                for (int k = 0; k < _worldSize; k++)
                    if (k != r) CudaDriverApi.cuStreamWaitEvent(stream, _summed[k], 0).ThrowOnError();
                CudaDriverApi.cuMemcpyDtoDAsync(pointers[r], _scratch[r], bytes, stream).ThrowOnError();
            }
            // The device buffers were written through raw pointers (see the host-synchronized path's note).
            for (int r = 0; r < _worldSize; r++)
                ((CudaStorage)tensors[r].Storage).MarkDeviceModified();
            if (hostBytes == 0)
                _counters?.RecordOnDevices(byteCount, synchronizations: 0);
            else
                _counters?.RecordThroughHost(byteCount, hostBytes, synchronizations: 0);
        }

        /// <summary>Whether rank <paramref name="rank"/> copies a partial other than rank 0's in from the host (rank 0's goes
        /// straight into its scratch).</summary>
        private bool NeedsLanding(int rank)
        {
            for (int k = 1; k < _worldSize; k++)
                if (!ReadsInPlace(rank, k)) return true;
            return false;
        }

        /// <summary>Rounded up to a MiB and at least twice <paramref name="current"/>, so a prompt chunk's growing partials do
        /// not reallocate every step and the retired buffers hold less than the live one.</summary>
        private static long Grown(long bytes, long current) => (Math.Max(bytes, 2 * current) + (1L << 20) - 1) & ~((1L << 20) - 1);

        /// <summary>Rank <paramref name="rank"/>'s pinned host buffer of at least <paramref name="bytes"/>, its partial's copy
        /// for the ranks that cannot read it in place. A smaller one is retired, not freed (a recording keeps the buffers it
        /// was recorded with, as <see cref="Scratch"/>). Portable, so every rank's context copies from it at the DMA rate
        /// (and a recording may hold the copies: a pageable host copy cannot be recorded).</summary>
        private IntPtr HostPartial(int rank, long bytes)
        {
            if (_hostPartialBytes[rank] >= bytes) return _hostPartial[rank];
            if (_hostPartial[rank] != IntPtr.Zero) _retiredHost.Add(_hostPartial[rank]);
            long size = Grown(bytes, _hostPartialBytes[rank]);
            CudaDriverApi.cuMemHostAlloc(out _hostPartial[rank], new UIntPtr((ulong)size), CudaDriverApi.CU_MEMHOSTALLOC_PORTABLE).ThrowOnError();
            _hostPartialBytes[rank] = size;
            return _hostPartial[rank];
        }

        /// <summary>Rank <paramref name="rank"/>'s device buffer for a peer's partial copied in from the host, retired as
        /// <see cref="Scratch"/> when it grows.</summary>
        private IntPtr Landing(int rank, long bytes)
        {
            if (_landingBytes[rank] >= bytes) return _landing[rank];
            _allocators[rank].Context.MakeCurrent();
            if (_landing[rank] != IntPtr.Zero) _retiredScratch.Add((rank, _landing[rank]));
            long size = Grown(bytes, _landingBytes[rank]);
            CudaDriverApi.cuMemAlloc(out _landing[rank], new UIntPtr((ulong)size)).ThrowOnError();
            _landingBytes[rank] = size;
            return _landing[rank];
        }

        /// <summary>Pinned host buffers a larger one replaced (<see cref="HostPartial"/>).</summary>
        private readonly List<IntPtr> _retiredHost = new();

        /// <summary>Rank <paramref name="rank"/>'s scratch of at least <paramref name="bytes"/>. A smaller one is retired, not
        /// freed: a recorded decode step (one graph over every rank, RankedDecodeCapture) keeps reading the scratch it was
        /// recorded with, so a longer prompt's partials growing it must not free it under the recording. Each new one is at
        /// least twice the last, so the retired ones hold less than the live one; all go at <see cref="Dispose"/>.</summary>
        private IntPtr Scratch(int rank, long bytes)
        {
            if (_scratchBytes[rank] >= bytes) return _scratch[rank];
            CudaAllocator a = _allocators[rank];
            a.Context.MakeCurrent();
            if (_scratch[rank] != IntPtr.Zero) _retiredScratch.Add((rank, _scratch[rank]));
            long size = Grown(bytes, _scratchBytes[rank]);
            CudaDriverApi.cuMemAlloc(out _scratch[rank], new UIntPtr((ulong)size)).ThrowOnError();
            _scratchBytes[rank] = size;
            return _scratch[rank];
        }

        /// <summary>Scratch buffers a larger one replaced (<see cref="Scratch"/>), by rank.</summary>
        private readonly List<(int Rank, IntPtr Buffer)> _retiredScratch = new();

        /// <summary>
        /// Add rank <paramref name="srcRank"/>'s partial into rank <paramref name="dstRank"/>'s through host memory, for a
        /// pair without peer access. Returns the bytes moved: two downloads and one upload. The contexts are looked up by
        /// rank, not by CUDA device ordinal. The two agree for a group that owns devices 0..n-1, but a stage's subset starts
        /// at another device, and indexing by ordinal would select another stage's context or fall outside the array.
        /// </summary>
        private unsafe long AllReduceViaHost(int dstRank, int srcRank, Tensor dst, Tensor src, int elementCount, long byteCount)
        {
            // Copy src (GPU i) → host, copy dst (GPU 0) → host, add on host,
            // then upload result back to GPU 0.  When CUDA kernels are
            // unavailable we cannot use LaunchBinaryF32 on device, so the
            // entire reduce happens on the CPU.
            var srcBuf = new float[elementCount];
            var dstBuf = new float[elementCount];
            fixed (float* srcPtr = srcBuf)
            fixed (float* dstPtr = dstBuf)
            {
                _allocators[srcRank].Context.MakeCurrent();
                CudaDriverApi.cuMemcpyDtoH((IntPtr)srcPtr, DevicePtr(src),
                    new UIntPtr((ulong)byteCount)).ThrowOnError();

                _allocators[dstRank].Context.MakeCurrent();
                CudaDriverApi.cuMemcpyDtoH((IntPtr)dstPtr, DevicePtr(dst),
                    new UIntPtr((ulong)byteCount)).ThrowOnError();

                for (int j = 0; j < elementCount; j++)
                    dstBuf[j] += srcBuf[j];

                _allocators[dstRank].Context.MakeCurrent();
                CudaDriverApi.cuMemcpyHtoD(DevicePtr(dst), (IntPtr)dstPtr,
                    new UIntPtr((ulong)byteCount)).ThrowOnError();
            }
            return 3 * byteCount;
        }

        /// <summary>Copy rank <paramref name="srcRank"/>'s sum over rank <paramref name="dstRank"/>'s tensor through host
        /// memory (one download, one upload, which is the returned byte count), with contexts looked up by rank as in
        /// <see cref="AllReduceViaHost"/>.</summary>
        private unsafe long BroadcastViaHost(int srcRank, int dstRank, Tensor src, Tensor dst, long byteCount)
        {
            int elementCount = (int)src.Storage.ElementCount;
            var hostBuf = new float[elementCount];
            fixed (float* hostPtr = hostBuf)
            {
                _allocators[srcRank].Context.MakeCurrent();
                CudaDriverApi.cuMemcpyDtoH((IntPtr)hostPtr, DevicePtr(src),
                    new UIntPtr((ulong)byteCount)).ThrowOnError();

                _allocators[dstRank].Context.MakeCurrent();
                CudaDriverApi.cuMemcpyHtoD(DevicePtr(dst), (IntPtr)hostPtr,
                    new UIntPtr((ulong)byteCount)).ThrowOnError();
            }
            return 2 * byteCount;
        }

        /// <summary>Free this communicator's own staging buffer, scratch buffers and events. The allocators are never
        /// released here: a group's are released by the group, and a subset's belong to the group it was split from.</summary>
        public void Dispose()
        {
            if (_stagingBuffer != IntPtr.Zero)
            {
                _allocators[0].Context.MakeCurrent();
                CudaDriverApi.cuMemFree(_stagingBuffer);
                _stagingBuffer = IntPtr.Zero;
                _stagingBufferBytes = 0;
            }
            foreach ((int rank, IntPtr buffer) in _retiredScratch)
            {
                _allocators[rank].Context.MakeCurrent();
                _allocators[rank].Stream.Synchronize();
                CudaDriverApi.cuMemFree(buffer);
            }
            _retiredScratch.Clear();
            for (int r = 0; r < _worldSize; r++)
            {
                if (_ready[r] == IntPtr.Zero && _scratch[r] == IntPtr.Zero && _landing[r] == IntPtr.Zero) continue;
                _allocators[r].Context.MakeCurrent();
                _allocators[r].Stream.Synchronize();
                if (_scratch[r] != IntPtr.Zero) CudaDriverApi.cuMemFree(_scratch[r]);
                if (_landing[r] != IntPtr.Zero) CudaDriverApi.cuMemFree(_landing[r]);
                if (_ready[r] != IntPtr.Zero) CudaDriverApi.cuEventDestroy(_ready[r]);
                if (_summed[r] != IntPtr.Zero) CudaDriverApi.cuEventDestroy(_summed[r]);
                _scratch[r] = _landing[r] = _ready[r] = _summed[r] = IntPtr.Zero;
                _landingBytes[r] = 0;
                _scratchBytes[r] = 0;
            }
            // Every rank's stream is done (above): no copy reads the pinned host buffers any more.
            foreach (IntPtr host in _retiredHost) CudaDriverApi.cuMemFreeHost(host);
            _retiredHost.Clear();
            for (int r = 0; r < _worldSize; r++)
            {
                if (_hostPartial[r] == IntPtr.Zero) continue;
                CudaDriverApi.cuMemFreeHost(_hostPartial[r]);
                _hostPartial[r] = IntPtr.Zero;
                _hostPartialBytes[r] = 0;
            }
        }
    }
}
