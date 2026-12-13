// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using TensorSharp.Cuda.Interop;

namespace TensorSharp.Cuda
{
    /// <summary>
    /// Host-to-device uploads of pageable host memory through a ring of page-locked memory, so the host does not wait for the
    /// device. A copy from pageable memory has the driver synchronize with the stream before it stages the bytes: an input
    /// uploaded behind a long stage of a pipelined prompt waited for that stage (nsys, DeepSeek V4.1 over four A40s: a 4K
    /// prompt's ~30 mask uploads a stage held the host 6.1 s of an 8.7 s prompt, the other stages idle meanwhile). Here the
    /// bytes are copied into the ring on the host and the device copies them from there, in stream order, after an event
    /// marks each slot's copy; a slot is reused once its event completed (the device long past it in practice). The copy is
    /// ordered on the given stream as the pageable one was, and the source may be reused on return.
    /// </summary>
    internal sealed class CudaUploadStaging : IDisposable
    {
        /// <summary>Uploads of fewer bytes go as they did (the driver stages small pageable copies without the wait cost
        /// mattering).</summary>
        internal const long MinBytes = 64 * 1024;

        /// <summary>The ring's size, its hard ceiling (one ring an allocator, page-locked with cuMemHostAlloc and freed with it: no
        /// host range is registered); a larger upload goes through it in pieces of a quarter of it.</summary>
        internal const long RingBytes = 64L << 20;

        private readonly CudaAllocator _allocator;
        private readonly object _sync = new();
        private readonly Queue<(long Start, long Bytes, IntPtr Event)> _pending = new();
        private readonly Stack<IntPtr> _events = new();
        private IntPtr _ring;
        private long _head;
        private bool _unavailable, _disposed;
        private static int s_pinFailureWarned;

        internal CudaUploadStaging(CudaAllocator allocator) => _allocator = allocator;

        /// <summary>Bytes the ring has carried (tests, probes).</summary>
        internal long StagedBytes { get; private set; }

        /// <summary>
        /// Copy <paramref name="bytes"/> bytes at <paramref name="source"/> (host) to <paramref name="destination"/> (device) on
        /// <paramref name="stream"/> through the ring. False (nothing done: the caller copies as before) where the ring cannot be
        /// made or the allocator's stream is being captured (a recorded copy node would read a slot later reuse overwrites).
        /// </summary>
        internal unsafe bool TryUpload(IntPtr destination, IntPtr source, long bytes, IntPtr stream)
        {
            if (bytes < MinBytes || CudaGraphCapture.IsCapturing(_allocator)) return false;
            lock (_sync)
            {
                if (_disposed || _unavailable) return false;
                _allocator.Context.MakeCurrent();
                if (_ring == IntPtr.Zero)
                {
                    int status = CudaDriverApi.cuMemHostAlloc(out _ring, new UIntPtr((ulong)RingBytes), 0);
                    if (status != 0)
                    {
                        _ring = IntPtr.Zero;
                        _unavailable = true;
                        if (System.Threading.Interlocked.Exchange(ref s_pinFailureWarned, 1) == 0)
                            Console.Error.WriteLine($"WARNING: CUDA upload staging: the host refused {RingBytes >> 20} MiB of page-locked memory " +
                                $"(CUDA error {status}); host uploads of {MinBytes >> 10} KiB and more go from pageable memory, each waiting for " +
                                "its stream's earlier work (a pipelined prompt's stages then run one after another).");
                        return false;
                    }
                }
                long piece = RingBytes / 4;
                for (long done = 0; done < bytes; done += piece)
                {
                    long n = Math.Min(piece, bytes - done);
                    long at = Reserve(n);
                    Buffer.MemoryCopy((void*)(source + (nint)done), (void*)(_ring + (nint)at), n, n);
                    CudaDriverApi.cuMemcpyHtoDAsync(destination + (nint)done, _ring + (nint)at, new UIntPtr((ulong)n), stream).ThrowOnError();
                    IntPtr ev = _events.Count > 0 ? _events.Pop() : NewEvent();
                    CudaDriverApi.cuEventRecord(ev, stream).ThrowOnError();
                    _pending.Enqueue((at, n, ev));
                }
                StagedBytes += bytes;
                return true;
            }
        }

        /// <summary>The ring offset of <paramref name="n"/> free bytes (n at most a quarter of the ring): at the head, or at the
        /// ring's start when they do not fit before its end. Every pending slot they overlap is waited for: the newest such
        /// slot's event, which completes after the older slots' copies (one stream), then every slot up to it is released.</summary>
        private long Reserve(long n)
        {
            if (_head + n > RingBytes) _head = 0;
            long start = _head, end = start + n;
            int through = PendingThrough(_pending, start, end);
            if (through > 0)
            {
                IntPtr last = IntPtr.Zero;
                int i = 0;
                foreach ((_, _, IntPtr ev) in _pending)
                    if (++i == through) { last = ev; break; }
                CudaDriverApi.cuEventSynchronize(last).ThrowOnError();
                for (i = 0; i < through; i++) _events.Push(_pending.Dequeue().Event);
            }
            _head = end;
            return start;
        }

        /// <summary>
        /// How many of the oldest pending slots a new slot [<paramref name="start"/>, <paramref name="end"/>) must wait for: up
        /// to and including the newest one it overlaps (0: none). Not only the oldest: a slot that wraps to the ring's start
        /// while the tail of the lap before still waits (the device far behind the host) lies past that tail, over the newer
        /// slots of the current lap. Checking the oldest alone had such a slot overwrite bytes whose copy had not run: a
        /// Qwen3-VL tower's first 8,112-patch encode on direct CUDA, its F32 weights uploading behind long kernels, read
        /// corrupt weights from block 9 on.
        /// </summary>
        internal static int PendingThrough(IEnumerable<(long Start, long Bytes, IntPtr Event)> pending, long start, long end)
        {
            int through = 0, i = 0;
            foreach ((long s, long b, _) in pending)
            {
                i++;
                if (s < end && s + b > start) through = i;
            }
            return through;
        }

        private static IntPtr NewEvent()
        {
            // CU_EVENT_DISABLE_TIMING
            CudaDriverApi.cuEventCreate(out IntPtr ev, 2).ThrowOnError();
            return ev;
        }

        public void Dispose()
        {
            lock (_sync)
            {
                if (_disposed) return;
                _disposed = true;
                _allocator.Context.MakeCurrent();
                while (_pending.Count > 0)
                {
                    (_, _, IntPtr ev) = _pending.Dequeue();
                    CudaDriverApi.cuEventSynchronize(ev);
                    CudaDriverApi.cuEventDestroy(ev);
                }
                while (_events.Count > 0) CudaDriverApi.cuEventDestroy(_events.Pop());
                if (_ring != IntPtr.Zero) CudaDriverApi.cuMemFreeHost(_ring);
                _ring = IntPtr.Zero;
            }
        }
    }
}
