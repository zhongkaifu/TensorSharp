// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The staging below follows Magnitude's prompt conveyor (https://github.com/magnitudedev/magnitude, Apache-2.0,
// inference/engine/executor/src/experts/watcher/scratch.rs at 61035d0b: a group's cold experts read once into host records,
// copied onto the device round by round, the next round read while the device takes the last), as ggml_cuda's
// moe_routes_on_device does (TensorSharp.GGML.Native/ggml_ops_moe.cpp).
using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using TensorSharp.Cuda.Interop;
using TensorSharp.Graph;

namespace TensorSharp.Cuda
{
    /// <summary>
    /// Host experts copied to the device where their bytes are pageable: a model file's mapping the host could not page-lock
    /// (a container that refuses long-term pins of file pages, or more experts than the pin budget) and no packed pinned
    /// copy. A copy from pageable memory goes through the driver's bounce buffer on the calling thread and faults the mapping
    /// in one page at a time: DeepSeek V4.1's cold experts arrived at 2.3 GB/s that way on an A40 VM (ggml_cuda's mapped
    /// stream, dsv41-gaps-report.md), against 6.8 GB/s through ggml_cuda's conveyor. Here they go through two page-locked
    /// halves: the expert host reads a half's experts from the model's files with parallel reads
    /// (<see cref="IGraphExpertHost.ReadMapped"/>), the half's copies are queued on the stream (DMA), and the other half is
    /// read meanwhile; a half is refilled once its copies have run. Copies from page-locked sources go as they are.
    /// </summary>
    internal sealed class CudaExpertConveyor : IDisposable
    {
        /// <summary>Bytes of a half: ggml_cuda's conveyor uses 512 MB groups; a quarter GB a half keeps the reads and the copies
        /// overlapping on a layer of a few hundred MB.</summary>
        internal const long DefaultHalfBytes = 256L << 20;

        private readonly CudaAllocator _cuda;
        private readonly long _halfBytes;
        private readonly IntPtr[] _half = new IntPtr[2];
        private readonly IntPtr[] _copied = new IntPtr[2];
        private int _next;

        /// <summary>Bytes staged through the halves and through direct copies (tests, diagnostics).</summary>
        internal long ConveyedBytes { get; private set; }
        internal long DirectBytes { get; private set; }

        /// <summary>Sources the expert host could not read from its files (copied through the mapping instead, in parallel).</summary>
        internal long MappedFallbackBytes { get; private set; }

        public CudaExpertConveyor(CudaAllocator cuda, long halfBytes = DefaultHalfBytes)
        {
            _cuda = cuda;
            _halfBytes = Math.Max(1L << 20, halfBytes);
        }

        /// <summary>Whether [<paramref name="source"/>, + <paramref name="bytes"/>) is page-locked (a DMA source as it is).</summary>
        internal static bool IsLocked(IntPtr source, long bytes)
            => bytes > 0 && CudaHostPins.LockedBytesIn(source.ToInt64(), source.ToInt64() + bytes) >= bytes;

        /// <summary>
        /// Queue every copy (device <c>Destination</c> from host <c>Source</c>, <c>Bytes</c>) on <paramref name="stream"/>: the pinned
        /// sources (<c>Pinned</c>, or page-locked ranges) directly, the pageable ones through the halves. Returns once the last
        /// copy is queued (the last half's reads done); the copies complete in stream order before the work queued after them.
        /// Throws where a copy fails.
        /// </summary>
        public void Stage(IReadOnlyList<(IntPtr Destination, IntPtr Source, long Bytes, bool Pinned)> copies, IGraphExpertHost host, IntPtr stream)
        {
            _cuda.Context.MakeCurrent();
            var pageable = new List<(IntPtr Destination, IntPtr Source, long Bytes)>();
            foreach (var (dst, src, bytes, pinned) in copies)
            {
                if (bytes <= 0) continue;
                if (pinned || IsLocked(src, bytes) || bytes > _halfBytes)
                {
                    // A source larger than a half (no expert matrix is) goes as it is.
                    Check(CudaHostPins.CopyToDevice(dst, src, bytes, stream), dst, bytes);
                    DirectBytes += bytes;
                }
                else pageable.Add((dst, src, bytes));
            }
            if (pageable.Count == 0) return;
            EnsureHalves();
            int at = 0;
            while (at < pageable.Count)
            {
                int h = _next;
                _next ^= 1;
                // The half's last copies (queued one round ago, or by an earlier call) have run before it is written again.
                CudaDriverApi.cuEventSynchronize(_copied[h]).ThrowOnError();
                var reads = new List<(IntPtr Source, long Bytes, IntPtr Destination)>();
                var queued = new List<(IntPtr Destination, IntPtr From, long Bytes)>();
                long used = 0;
                while (at < pageable.Count && used + pageable[at].Bytes <= _halfBytes)
                {
                    var (dst, src, bytes) = pageable[at++];
                    IntPtr into = _half[h] + (nint)used;
                    reads.Add((src, bytes, into));
                    queued.Add((dst, into, bytes));
                    used += (bytes + 255) / 256 * 256;
                }
                if (host == null || !host.ReadMapped(reads))
                {
                    CopyThroughMapping(reads);
                    foreach (var r in reads) MappedFallbackBytes += r.Bytes;
                }
                foreach (var (dst, from, bytes) in queued)
                {
                    Check(CudaDriverApi.cuMemcpyHtoDAsync(dst, from, new UIntPtr((ulong)bytes), stream), dst, bytes);
                    ConveyedBytes += bytes;
                }
                CudaDriverApi.cuEventRecord(_copied[h], stream).ThrowOnError();
            }
        }

        /// <summary>The reads as parallel copies from the mappings (each thread faulting its own pieces).</summary>
        private static unsafe void CopyThroughMapping(List<(IntPtr Source, long Bytes, IntPtr Destination)> reads)
            => Parallel.ForEach(reads, new ParallelOptions { MaxDegreeOfParallelism = 16 },
                r => Buffer.MemoryCopy((void*)r.Source, (void*)r.Destination, r.Bytes, r.Bytes));

        private void EnsureHalves()
        {
            if (_half[0] != IntPtr.Zero) return;
            for (int h = 0; h < 2; h++)
            {
                if (CudaDriverApi.cuMemHostAlloc(out _half[h], new UIntPtr((ulong)_halfBytes), CudaDriverApi.CU_MEMHOSTALLOC_PORTABLE) != 0)
                {
                    Release();
                    throw new InvalidOperationException($"the expert conveyor could not page-lock {_halfBytes >> 20} MiB of host staging");
                }
                CudaDriverApi.cuEventCreate(out _copied[h], 0x2 /* DISABLE_TIMING */).ThrowOnError();
            }
        }

        private static void Check(int rc, IntPtr dst, long bytes)
        {
            if (rc != 0)
                throw new InvalidOperationException($"the expert conveyor's copy of {bytes} bytes to 0x{dst.ToInt64():x} failed (CUDA error {rc})");
        }

        private void Release()
        {
            for (int h = 0; h < 2; h++)
            {
                if (_copied[h] != IntPtr.Zero)
                {
                    CudaDriverApi.cuEventSynchronize(_copied[h]);
                    CudaDriverApi.cuEventDestroy(_copied[h]);
                    _copied[h] = IntPtr.Zero;
                }
                if (_half[h] != IntPtr.Zero)
                {
                    CudaDriverApi.cuMemFreeHost(_half[h]);
                    _half[h] = IntPtr.Zero;
                }
            }
        }

        public void Dispose()
        {
            _cuda.Context.MakeCurrent();
            Release();
        }
    }
}
