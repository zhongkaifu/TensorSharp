// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using TensorSharp.Cuda.Interop;
using TensorSharp.Graph;

namespace TensorSharp.Cuda
{
    /// <summary>
    /// A layer split's boundary from one CUDA device to the next: the rows a stage's run kept on its device copied to the next
    /// stage's device, ordered on the two devices' streams by an event each way, so the host never waits for either device.
    /// Peer to peer where the pair passes the tensor-parallel groups' peer self-test (a copy and a kernel read across the
    /// pair); otherwise through one page-locked host buffer the link keeps (devices without peer access, a pair whose
    /// self-test failed, TENSORSHARP_TP_DISABLE_P2P=1). A stage's rows had been read back into a managed array (the host
    /// waiting for the stage), cloned, and uploaded from a fresh host mirror on the next device.
    /// </summary>
    /// <remarks>
    /// The order of one hand-off: the source stream records "produced" after the work that wrote the rows (staged: after
    /// copying them down into the buffer); the destination stream waits for it, copies (peer, or the staged buffer up), and
    /// records "consumed". A peer copy reads the source rows on the destination's stream, so the source stream waits for
    /// "consumed" before its later work: that lets the caller release the source rows at once (their memory goes back to the
    /// source device's pool, whose next user runs on the source stream). A staged copy read them on the source stream
    /// already, so its source stream waits for "consumed" only before the next copy down into the buffer, which must not
    /// overwrite bytes the destination has not read yet: the source device runs its next chunk meanwhile (it had waited for
    /// the next stage to finish the chunk before and take this one, the slower stage's pace). The waits are recorded when
    /// the call is made (cuStreamWaitEvent takes the event's latest record), so one pair of events serves every hand-off of
    /// the link.
    /// </remarks>
    internal sealed class CudaStageLink : IDisposable
    {
        /// <summary>The peer self-test's answer for each ordered device pair, once a process (the devices' primary contexts
        /// are shared, so is their peer access).</summary>
        private static readonly ConcurrentDictionary<(int From, int To), (bool Peer, string Why)> s_pairs = new();

        /// <summary>One self-test at a time (each enables, and may disable, peer access).</summary>
        private static readonly object s_probeLock = new();

        /// <summary>Tests: self-tests a link ran at its first hand-off (its pair not probed at the mesh's setup,
        /// <see cref="ProbeStagePairs"/>).</summary>
        internal static int ProbesAtHandOff;

        /// <summary>
        /// The peer self-test of each boundary of a layer split over <paramref name="stages"/> (stage i's device to stage i + 1's;
        /// a null or repeated device: none), run once at the mesh's setup with every one of those devices idle, its answer kept
        /// for the process. A link that probed at its first hand-off enabled peer access both ways, ran a round trip and disabled
        /// it again (the A40 pairs fail the round trip) while the first stage's work was still in flight, and that corrupted the
        /// first stage's results: StageHandOffTests' mistral3 over two direct-CUDA stages, as a process's first CUDA work, gave
        /// logits 1.06 apart once in seven runs (none in ten with the probe skipped, TENSORSHARP_TP_DISABLE_P2P=1).
        /// </summary>
        public static void ProbeStagePairs(IReadOnlyList<CudaAllocator> stages)
        {
            if (stages == null) return;
            lock (s_probeLock)
            {
                bool idle = false;
                for (int i = 0; i + 1 < stages.Count; i++)
                {
                    CudaAllocator from = stages[i], to = stages[i + 1];
                    if (from == null || to == null || from.DeviceId == to.DeviceId || s_pairs.ContainsKey((from.DeviceId, to.DeviceId))) continue;
                    if (!idle)
                    {
                        foreach (CudaAllocator device in stages)
                            if (device != null) Idle(device);
                        idle = true;
                    }
                    Keep(from, to, Probe(from, to));
                }
            }
        }

        /// <summary>The pair's answer: kept from the mesh's setup, else probed now with both devices idle first.</summary>
        private static (bool Peer, string Why) PairOf(CudaAllocator from, CudaAllocator to)
        {
            if (s_pairs.TryGetValue((from.DeviceId, to.DeviceId), out var known)) return known;
            lock (s_probeLock)
            {
                if (s_pairs.TryGetValue((from.DeviceId, to.DeviceId), out known)) return known;
                if (from.DeviceId != to.DeviceId)
                {
                    Idle(from);
                    Idle(to);
                    ProbesAtHandOff++;
                }
                return Keep(from, to, Probe(from, to));
            }
        }

        /// <summary>The answer for both directions (the self-test enables and round-trips both).</summary>
        private static (bool, string) Keep(CudaAllocator from, CudaAllocator to, (bool, string) answer)
        {
            s_pairs[(from.DeviceId, to.DeviceId)] = answer;
            s_pairs.TryAdd((to.DeviceId, from.DeviceId), answer);
            return answer;
        }

        /// <summary>Wait for every stream of the device's context: nothing in flight while peer access changes.</summary>
        private static void Idle(CudaAllocator device)
        {
            device.Context.MakeCurrent();
            CudaDriverApi.cuCtxSynchronize().ThrowOnError();
        }

        private readonly CudaAllocator _from, _to;
        private IntPtr _produced, _consumed, _staging;
        private long _stagingBytes;
        private bool _consumedRecorded;

        public CudaStageLink(CudaAllocator from, CudaAllocator to)
        {
            _from = from ?? throw new ArgumentNullException(nameof(from));
            _to = to ?? throw new ArgumentNullException(nameof(to));
            (Peer, Why) = PairOf(from, to);
            const uint disableTiming = 0x2;   // CU_EVENT_DISABLE_TIMING
            from.Context.MakeCurrent();
            CudaDriverApi.cuEventCreate(out _produced, disableTiming).ThrowOnError();
            to.Context.MakeCurrent();
            CudaDriverApi.cuEventCreate(out _consumed, disableTiming).ThrowOnError();
            Console.WriteLine($"  Layer split: stage rows GPU {from.DeviceId} -> GPU {to.DeviceId} " +
                (Peer ? "peer to peer" : "through a page-locked host buffer") + $" ({Why}), ordered on the devices (no host wait).");
        }

        /// <summary>Whether the link copies peer to peer (else through its page-locked buffer).</summary>
        public bool Peer { get; }

        /// <summary>Tests: every link copies through its page-locked buffer, peer pairs too (the path pairs without peer
        /// access take).</summary>
        internal static bool StagedForTests { get; set; }

        /// <summary>Why the link takes its path (the self-test's answer).</summary>
        public string Why { get; }

        /// <summary>Peer access for the pair, enabled and self-tested both ways as a tensor-parallel group's pairs are (a
        /// virtualized PCIe switch can grant peer access while dropping peer traffic): false with why where it is not.</summary>
        private static (bool, string) Probe(CudaAllocator from, CudaAllocator to)
        {
            if (from.DeviceId == to.DeviceId) return (true, "one device");
            if (CudaStorage.DisableP2P) return (false, "TENSORSHARP_TP_DISABLE_P2P=1");
            if (from.Kernels == null || to.Kernels == null) return (false, "no kernels to self-test peer reads with");
            try
            {
                CudaDriverApi.cuDeviceCanAccessPeer(out int forward, from.DeviceId, to.DeviceId).ThrowOnError();
                CudaDriverApi.cuDeviceCanAccessPeer(out int backward, to.DeviceId, from.DeviceId).ThrowOnError();
                if (forward != 1 || backward != 1) return (false, "the devices report no peer access");
                var pair = new[] { from, to };
                for (int i = 0; i < 2; i++)
                {
                    pair[i].Context.MakeCurrent();
                    int result = CudaDriverApi.cuCtxEnablePeerAccess(pair[1 - i].Context.Handle, 0);
                    if (result != 0 && result != 704) return (false, $"enabling peer access failed (CUDA error {result})");   // 704: already on
                }
                if (CudaP2PCommunicator.VerifyP2PRoundTrip(pair, 0, 1) && CudaP2PCommunicator.VerifyP2PRoundTrip(pair, 1, 0))
                    return (true, "peer self-test passed");
                // As a group demotes a pair: every cross-device copy of the process stages through the host from here.
                CudaStorage.MarkPeerAccessFailed(from.DeviceId, to.DeviceId);
                for (int i = 0; i < 2; i++)
                {
                    pair[i].Context.MakeCurrent();
                    CudaDriverApi.cuCtxDisablePeerAccess(pair[1 - i].Context.Handle);
                }
                return (false, "peer self-test failed");
            }
            catch (CudaException e)
            {
                return (false, $"peer probe failed: {e.Message}");
            }
        }

        /// <summary>
        /// Copy <paramref name="bytes"/> bytes of <paramref name="src"/> (on the link's source device, from byte
        /// <paramref name="srcOffset"/>) into <paramref name="dst"/> (on its destination device, from <paramref name="dstOffset"/>),
        /// ordered after the source stream's work so far and before its later work, and before the destination stream's later
        /// work. Nothing waits on the host. Returns the path it took.
        /// </summary>
        public GraphHandOffPath Copy(CudaStorage src, long srcOffset, CudaStorage dst, long dstOffset, long bytes)
        {
            if (!ReferenceEquals(src.AllocatorImpl, _from) || !ReferenceEquals(dst.AllocatorImpl, _to))
                throw new ArgumentException("the storages are not on the link's devices");
            // Host writes not yet on the source device go up first (on its stream, before the event).
            src.EnsureDeviceCurrent();
            IntPtr source = src.DevicePtrAtElement(0) + (nint)srcOffset, target = dst.DevicePtrAtElement(0) + (nint)dstOffset;
            IntPtr fromStream = _from.Stream.Handle, toStream = _to.Stream.Handle;
            var count = new UIntPtr((ulong)bytes);
            bool peer = Peer && !StagedForTests;
            if (peer)
            {
                _from.Context.MakeCurrent();
                CudaDriverApi.cuEventRecord(_produced, fromStream).ThrowOnError();
                _to.Context.MakeCurrent();
                CudaDriverApi.cuStreamWaitEvent(toStream, _produced, 0).ThrowOnError();
                CudaDriverApi.cuMemcpyPeerAsync(target, _to.Context.Handle, source, _from.Context.Handle, count, toStream).ThrowOnError();
            }
            else
            {
                EnsureStaging(bytes);
                _from.Context.MakeCurrent();
                // The last copy up out of the buffer comes first (see the remarks).
                if (_consumedRecorded) CudaDriverApi.cuStreamWaitEvent(fromStream, _consumed, 0).ThrowOnError();
                CudaDriverApi.cuMemcpyDtoHAsync(_staging, source, count, fromStream).ThrowOnError();
                CudaDriverApi.cuEventRecord(_produced, fromStream).ThrowOnError();
                _to.Context.MakeCurrent();
                CudaDriverApi.cuStreamWaitEvent(toStream, _produced, 0).ThrowOnError();
                CudaDriverApi.cuMemcpyHtoDAsync(target, _staging, count, toStream).ThrowOnError();
            }
            CudaDriverApi.cuEventRecord(_consumed, toStream).ThrowOnError();
            _consumedRecorded = true;
            if (peer)
            {
                _from.Context.MakeCurrent();
                CudaDriverApi.cuStreamWaitEvent(fromStream, _consumed, 0).ThrowOnError();
            }
            _to.Context.MakeCurrent();
            dst.MarkDeviceModified();
            return peer ? GraphHandOffPath.Peer : GraphHandOffPath.HostStaged;
        }

        /// <summary>A page-locked buffer of at least <paramref name="bytes"/>: grown (rarely: a longer prompt chunk) only once the
        /// destination has read the old one, the one host wait a link can make.</summary>
        private void EnsureStaging(long bytes)
        {
            if (_stagingBytes >= bytes) return;
            ReleaseStaging();
            // Whole MiBs, so a chunk a little longer than the last does not grow it again.
            long size = (bytes + (1L << 20) - 1) & ~((1L << 20) - 1);
            _from.Context.MakeCurrent();
            CudaDriverApi.cuMemHostAlloc(out _staging, new UIntPtr((ulong)size), CudaDriverApi.CU_MEMHOSTALLOC_PORTABLE).ThrowOnError();
            _stagingBytes = size;
        }

        private void ReleaseStaging()
        {
            if (_staging == IntPtr.Zero) return;
            if (_consumedRecorded)
            {
                _to.Context.MakeCurrent();
                CudaDriverApi.cuEventSynchronize(_consumed);
            }
            CudaDriverApi.cuMemFreeHost(_staging);
            _staging = IntPtr.Zero;
            _stagingBytes = 0;
        }

        public void Dispose()
        {
            if (_from.Context.IsDisposed || _to.Context.IsDisposed) return;   // the contexts took their events and buffers with them
            ReleaseStaging();
            if (_produced != IntPtr.Zero)
            {
                _from.Context.MakeCurrent();
                CudaDriverApi.cuEventDestroy(_produced);
                _produced = IntPtr.Zero;
            }
            if (_consumed != IntPtr.Zero)
            {
                _to.Context.MakeCurrent();
                CudaDriverApi.cuEventDestroy(_consumed);
                _consumed = IntPtr.Zero;
            }
        }
    }
}
