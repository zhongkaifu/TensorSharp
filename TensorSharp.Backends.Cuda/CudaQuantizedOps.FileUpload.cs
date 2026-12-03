// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using Microsoft.Win32.SafeHandles;
using TensorSharp.Cuda.Interop;

namespace TensorSharp.Cuda
{
    /// <summary>One quantized weight <see cref="CudaQuantizedOps.PreloadQuantizedWeightsFromFiles"/> makes resident: the device
    /// (<paramref name="Allocator"/>) and key its copy is found by, the ggml type and extents, its byte count, and the file and
    /// offset its bytes are at.</summary>
    public readonly record struct CudaFileWeight(CudaAllocator Allocator, IntPtr CacheKey, int GgmlType, long Ne0, long Ne1,
        long RawBytes, string Path, long Offset);

    public static partial class CudaQuantizedOps
    {
        /// <summary>Bytes a reader takes at a time: one file read and its device copies.</summary>
        private const long FileJobBytes = 64L << 20;

        /// <summary>Whether <see cref="PreloadQuantizedWeightsFromFiles"/> can upload a weight of this type and width as its file
        /// holds it (an NVFP4 matrix the FP4 kernels read is repacked as it becomes resident: the one-by-one path does that).</summary>
        public static bool TakesFileUpload(int ggmlType, long ne0)
            => SupportsQuantizedType(ggmlType) && !(ggmlType == 40 && CudaFp4Kernels.TakesWidth(ne0));

        /// <summary>
        /// Make <paramref name="weights"/> resident on their devices straight from the model files, the legacy DeepSeek loader's
        /// way (ggml_ops_deepseek4.cpp, and ggml_ops_weight_files.cpp for the GGML backends): each weight's device block is
        /// reserved first, then up to <paramref name="readers"/> threads each take one contiguous run (by bytes) of the
        /// weights in file order, read up to 64 MiB of adjacent weights at a time into a page-locked buffer and copy each to its
        /// device, stealing from the back of the furthest-behind run when done; the mapping is never touched. With
        /// <paramref name="dropPageCache"/> (Linux) each read range's page cache is dropped once its bytes are on the device.
        /// A weight already resident is skipped. The copies become visible only when every one is written; on a failure none
        /// does and the exception propagates. Returns the bytes written.
        /// </summary>
        /// <remarks>DeepSeek V4 0731 on four A40s through the one-by-one path (each of its 33,816 expert members copied out of
        /// the mapping in turn): 92 GB in 31.4 s; the legacy engine's loader read 90 GiB in 10.4 s.</remarks>
        public static long PreloadQuantizedWeightsFromFiles(IReadOnlyList<CudaFileWeight> weights, int readers, bool dropPageCache,
            string tag)
        {
            ArgumentNullException.ThrowIfNull(weights);
            var reserved = new List<(CacheKey Key, IntPtr Device, CudaFileWeight Weight, WeightArena Arena)>();
            lock (Sync)
            {
                var seen = new HashSet<CacheKey>();
                foreach (CudaFileWeight w in weights)
                {
                    if (w.Allocator == null || w.CacheKey == IntPtr.Zero || w.RawBytes <= 0 || w.Path == null || w.Offset < 0
                        || !TakesFileUpload(w.GgmlType, w.Ne0))
                        throw new ArgumentException($"{tag}: a weight the file upload cannot take ({w.GgmlType}, {w.RawBytes} bytes)", nameof(weights));
                    var key = new CacheKey(w.Allocator, w.CacheKey);
                    if (Cache.ContainsKey(key) || !seen.Add(key)) continue;
                    if (!Arenas.TryGetValue(w.Allocator, out WeightArena arena))
                    {
                        arena = new WeightArena(w.Allocator);
                        Arenas.Add(w.Allocator, arena);
                    }
                    reserved.Add((key, arena.Allocate(w.RawBytes), w, arena));
                }
            }
            if (reserved.Count == 0) return 0;
            bool published = false;
            try
            {
                long bytes = Upload(reserved, readers, dropPageCache, tag);
                lock (Sync)
                {
                    foreach (var (key, device, w, arena) in reserved)
                        Cache.Add(key, new DeviceWeight
                        {
                            DevicePtr = device,
                            RawBytes = w.RawBytes,
                            GgmlType = w.GgmlType,
                            SourceType = w.GgmlType,
                            Ne0 = w.Ne0,
                            Ne1 = w.Ne1,
                            DeviceId = w.Allocator.DeviceId,
                            ArenaBacked = true,
                            ArenaOwner = arena,
                        });
                    published = true;
                }
                return bytes;
            }
            finally
            {
                if (!published)
                    lock (Sync)
                        foreach (var (key, device, _, arena) in reserved)
                            if (!Cache.ContainsKey(key)) arena.Release(device);
            }
        }

        /// <summary>A run of adjacent file bytes one reader takes: the pieces of the weights it holds (weight, offset in the
        /// weight, length), in file order.</summary>
        private sealed class FileJob
        {
            public string Path;
            public long Offset;
            public long Length;
            public readonly List<(int Weight, long At, long Length)> Pieces = new();
        }

        private static long Upload(List<(CacheKey Key, IntPtr Device, CudaFileWeight Weight, WeightArena Arena)> reserved,
            int readers, bool dropPageCache, string tag)
        {
            // Jobs: the weights in file order, adjacent bytes of one file joined up to 64 MiB, a larger weight cut in pieces.
            var order = new int[reserved.Count];
            for (int i = 0; i < order.Length; i++) order[i] = i;
            Array.Sort(order, (a, b) =>
            {
                CudaFileWeight x = reserved[a].Weight, y = reserved[b].Weight;
                int c = string.CompareOrdinal(x.Path, y.Path);
                return c != 0 ? c : x.Offset.CompareTo(y.Offset);
            });
            var jobs = new List<FileJob>();
            long total = 0;
            foreach (int i in order)
            {
                CudaFileWeight w = reserved[i].Weight;
                total += w.RawBytes;
                for (long at = 0; at < w.RawBytes;)
                {
                    FileJob last = jobs.Count > 0 ? jobs[^1] : null;
                    long fileAt = w.Offset + at;
                    if (last == null || last.Path != w.Path || last.Offset + last.Length != fileAt || last.Length >= FileJobBytes)
                        jobs.Add(last = new FileJob { Path = w.Path, Offset = fileAt });
                    long n = Math.Min(w.RawBytes - at, FileJobBytes - last.Length);
                    last.Pieces.Add((i, at, n));
                    last.Length += n;
                    at += n;
                }
            }
            int threads = Math.Clamp(readers, 1, jobs.Count);
            var runs = new FileRuns(jobs, threads);
            Exception failure = null;
            var watch = Stopwatch.StartNew();
            void Worker(int k)
            {
                var handles = new Dictionary<string, SafeFileHandle>(StringComparer.Ordinal);
                IntPtr staging = IntPtr.Zero;
                CudaAllocator current = null;
                try
                {
                    // The driver allocates page-locked memory in the thread's current context (portable: every context uses it).
                    current = reserved[0].Weight.Allocator;
                    current.Context.MakeCurrent();
                    CudaDriverApi.cuMemHostAlloc(out staging, new UIntPtr((ulong)FileJobBytes), 0x1 /* PORTABLE */).ThrowOnError();
                    while (Volatile.Read(ref failure) == null && runs.Claim(k, out int index))
                    {
                        FileJob job = jobs[index];
                        if (!handles.TryGetValue(job.Path, out SafeFileHandle handle))
                            handles[job.Path] = handle = File.OpenHandle(job.Path, FileMode.Open, FileAccess.Read, FileShare.Read);
                        ReadExactly(handle, staging, job.Length, job.Offset, job.Path);
                        long at = 0;
                        foreach (var (weight, offset, length) in job.Pieces)
                        {
                            var r = reserved[weight];
                            if (!ReferenceEquals(current, r.Weight.Allocator))
                            {
                                r.Weight.Allocator.Context.MakeCurrent();
                                current = r.Weight.Allocator;
                            }
                            CudaDriverApi.cuMemcpyHtoD(r.Device + (nint)offset, staging + (nint)at, new UIntPtr((ulong)length)).ThrowOnError();
                            at += length;
                        }
                        if (dropPageCache && OperatingSystem.IsLinux())
                            _ = posix_fadvise(handle, job.Offset, job.Length, PosixFadvDontNeed);
                    }
                }
                catch (Exception e)
                {
                    Interlocked.CompareExchange(ref failure, e, null);
                }
                finally
                {
                    if (staging != IntPtr.Zero) CudaDriverApi.cuMemFreeHost(staging);
                    foreach (SafeFileHandle h in handles.Values) h.Dispose();
                }
            }
            // Every reader on a thread of its own: a reader makes its devices' contexts current, and the caller's must stay.
            var pool = new Thread[threads];
            for (int t = 0; t < pool.Length; t++)
            {
                int k = t;
                pool[t] = new Thread(() => Worker(k), 256 * 1024) { IsBackground = true, Name = "cuda-weight-files" };
                pool[t].Start();
            }
            foreach (Thread t in pool) t.Join();
            if (failure != null)
                throw new IOException($"{tag}: the weights could not be made resident from the model files: {failure.Message}", failure);
            double gib = total / (double)(1L << 30), seconds = watch.Elapsed.TotalSeconds;
            Console.Error.WriteLine($"[{tag}] {reserved.Count} weights, {gib:F1} GiB written to the devices from the model files in " +
                $"{seconds:F1}s ({gib / Math.Max(seconds, 1e-3):F1} GiB/s, {threads} readers); their page cache " +
                (dropPageCache && OperatingSystem.IsLinux() ? "dropped" : "kept"));
            return total;
        }

        private static unsafe void ReadExactly(SafeFileHandle handle, IntPtr destination, long bytes, long offset, string path)
        {
            for (long done = 0; done < bytes;)
            {
                int got = RandomAccess.Read(handle, new Span<byte>((void*)(destination + (nint)done), (int)(bytes - done)), offset + done);
                if (got <= 0) throw new EndOfStreamException($"{path}: {bytes - done} bytes short at offset {offset + done}");
                done += got;
            }
        }

        /// <summary>The jobs split over the readers as the legacy loader splits them: equal-byte contiguous runs, a reader done
        /// with its own taking the last job of the run with the most left (at least two, so its owner's next claim never names
        /// the same job).</summary>
        private sealed class FileRuns
        {
            private readonly int[] _next, _end;
            private readonly object _steal = new();

            public FileRuns(List<FileJob> jobs, int threads)
            {
                _next = new int[threads];
                _end = new int[threads];
                long total = 0;
                foreach (FileJob j in jobs) total += j.Length;
                int at = 0;
                long acc = 0;
                for (int k = 0; k < threads; k++)
                {
                    long target = (long)((double)total * (k + 1) / threads);
                    _next[k] = at;
                    while (at < jobs.Count && (acc < target || k == threads - 1))
                    {
                        acc += jobs[at].Length;
                        at++;
                        if (k == threads - 1 ? at == jobs.Count : acc >= target) break;
                    }
                    _end[k] = at;
                }
                _end[threads - 1] = jobs.Count;
            }

            public bool Claim(int k, out int index)
            {
                int own = Interlocked.Increment(ref _next[k]) - 1;
                if (own < Volatile.Read(ref _end[k])) { index = own; return true; }
                lock (_steal)
                {
                    int victim = -1, most = 0;
                    for (int v = 0; v < _next.Length; v++)
                    {
                        int left = Volatile.Read(ref _end[v]) - Volatile.Read(ref _next[v]);
                        if (left > most) { most = left; victim = v; }
                    }
                    if (victim < 0 || most < 2) { index = -1; return false; }
                    index = Volatile.Read(ref _end[victim]) - 1;
                    Volatile.Write(ref _end[victim], index);
                    return true;
                }
            }
        }

        private const int PosixFadvDontNeed = 4;

        [DllImport("libc", EntryPoint = "posix_fadvise")]
        private static extern int posix_fadvise(SafeFileHandle fd, long offset, long length, int advice);
    }
}
