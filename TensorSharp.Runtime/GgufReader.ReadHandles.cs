// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading;
using Microsoft.Win32.SafeHandles;

namespace TensorSharp.Runtime;

/// <summary>
/// Explicit, parallel reads of a mapped checkpoint into the page cache, through handles that are
/// opened ONCE per file and kept for the file's lifetime.
/// </summary>
/// <remarks>
/// A FUSE mount that does not keep its cache across opens (geesefs, measured on a 5090 VM: a
/// 64 MB range read through one descriptor went from 64 MB resident to 0 the moment a second
/// descriptor was opened, with the mapping still live) drops a file's ENTIRE page cache at every
/// open(). A warm-up that opened a fresh handle per call (or per worker, lazily) therefore threw
/// away what the previous one had read, and everything the loader had read before it. So every
/// explicit read of a model file goes through this pool, which is opened before the first byte is
/// read and never re-opened.
/// </remarks>
public partial class GgufFile
{
    /// <summary>Handles per file. One descriptor per reader keeps per-descriptor readahead on
    /// network filesystems (MooseFS lost ~3x with a shared cursor); geesefs scales with requests in
    /// flight (85 MB/s on one stream, 466 MB/s at 32, while another job was writing to the mount).</summary>
    internal const int ReadHandlePoolSize = 32;

    private SafeFileHandle[]? _readHandles;
    private readonly object _readHandleLock = new();

    /// <summary>The pool of read handles of this one file (not its shards), opened on first use.</summary>
    internal SafeFileHandle[] ReadHandles()
    {
        lock (_readHandleLock)
        {
            if (_readHandles != null)
                return _readHandles;
            var handles = new SafeFileHandle[ReadHandlePoolSize];
            try
            {
                for (int i = 0; i < handles.Length; i++)
                    handles[i] = File.OpenHandle(_path, FileMode.Open, FileAccess.Read, FileShare.Read);
            }
            catch
            {
                foreach (var handle in handles) handle?.Dispose();
                throw;
            }
            return _readHandles = handles;
        }
    }

    /// <summary>Open every file's read pool now, before the loader reads tensor data: an open after
    /// that point could drop pages already read (see the type remarks).</summary>
    public void OpenReadHandles()
    {
        ReadHandles();
        foreach (var shard in _shards)
            shard.ReadHandles();
    }

    private void DisposeReadHandles()
    {
        lock (_readHandleLock)
        {
            if (_readHandles == null) return;
            foreach (var handle in _readHandles) handle?.Dispose();
            _readHandles = null;
        }
    }

    /// <summary>The file (this one or a shard) and file offset of a pointer into a mapped view, or
    /// false when the pointer is not inside one.</summary>
    public unsafe bool TryResolveMapped(IntPtr pointer, long bytes, out GgufFile file, out long offset)
    {
        file = null!;
        offset = 0;
        long p = pointer.ToInt64();
        foreach (var candidate in Files())
        {
            if (candidate._mappedBase == null) continue;
            long start = (long)candidate._mappedBase, length = candidate._stream.Length;
            if (p >= start && p + bytes <= start + length)
            {
                file = candidate;
                offset = p - start;
                return true;
            }
        }
        return false;
    }

    private IEnumerable<GgufFile> Files()
    {
        yield return this;
        foreach (var shard in _shards)
            yield return shard;
    }

    /// <summary>
    /// Read the mapped byte ranges <paramref name="ranges"/> (pointers into this checkpoint's views)
    /// into the page cache with up to <paramref name="threads"/> parallel large reads. Ranges are
    /// resolved to files, sorted, coalesced across gaps up to 1 MiB, and each worker reads one
    /// contiguous share. Pointers outside every view are skipped. Returns the bytes read.
    /// </summary>
    public long WarmMappedRanges(IReadOnlyList<(IntPtr Pointer, long Bytes)> ranges, int threads,
        CancellationToken cancel = default)
    {
        var fileRanges = new List<(GgufFile File, long Offset, long Length)>(ranges.Count);
        foreach (var (pointer, bytes) in ranges)
            if (bytes > 0 && TryResolveMapped(pointer, bytes, out var file, out long offset))
                fileRanges.Add((file, offset, bytes));
        return WarmFileRanges(fileRanges, threads, cancel);
    }

    /// <summary>As <see cref="WarmMappedRanges"/>, for (file, offset, length) ranges of this checkpoint.</summary>
    internal static long WarmFileRanges(List<(GgufFile File, long Offset, long Length)> ranges, int threads,
        CancellationToken cancel = default)
    {
        const long Gap = 1L << 20;
        const int Chunk = 8 << 20;
        if (ranges.Count == 0) return 0;
        ranges.Sort((a, b) => a.File == b.File ? a.Offset.CompareTo(b.Offset)
            : string.CompareOrdinal(a.File._path, b.File._path));
        var merged = new List<(GgufFile File, long Offset, long Length)>();
        foreach (var r in ranges)
        {
            if (merged.Count > 0 && merged[^1].File == r.File && r.Offset <= merged[^1].Offset + merged[^1].Length + Gap)
            {
                var last = merged[^1];
                merged[^1] = (last.File, last.Offset, Math.Max(last.Offset + last.Length, r.Offset + r.Length) - last.Offset);
            }
            else merged.Add(r);
        }
        long total = 0;
        foreach (var r in merged) total += r.Length;
        int workers = (int)Math.Clamp((total + Chunk - 1) / Chunk, 1, Math.Max(1, threads));
        long share = (total + workers - 1) / workers;
        long read = 0;
        RunReaders(workers, worker =>
        {
            long begin = worker * share, end = Math.Min(total, begin + share), position = 0, local = 0;
            byte[] buffer = ArrayPool<byte>.Shared.Rent(Chunk);
            try
            {
                foreach (var r in merged)
                {
                    if (position + r.Length <= begin) { position += r.Length; continue; }
                    if (position >= end || cancel.IsCancellationRequested) break;
                    SafeFileHandle handle = r.File.ReadHandles()[worker % ReadHandlePoolSize];
                    long from = Math.Max(begin - position, 0), to = Math.Min(end - position, r.Length);
                    for (long at = from; at < to && !cancel.IsCancellationRequested;)
                    {
                        int count = (int)Math.Min(Chunk, to - at);
                        int got = RandomAccess.Read(handle, buffer.AsSpan(0, count), r.Offset + at);
                        if (got <= 0) break;
                        at += got;
                        local += got;
                    }
                    position += r.Length;
                }
            }
            catch (IOException) { }
            finally
            {
                ArrayPool<byte>.Shared.Return(buffer);
                Interlocked.Add(ref read, local);
            }
        });
        cancel.ThrowIfCancellationRequested();
        return read;
    }

    /// <summary>
    /// Copy the mapped bytes at <paramref name="pointer"/> (inside one of this checkpoint's views) to
    /// <paramref name="destination"/> with explicit parallel reads of the file, or return false when the
    /// pointer is in no view. A copy through the mapping faults under the view's page advice: a table
    /// advised for random access reads 4 KB a fault, and Flash Next's 28.8 GB PLE table had not finished
    /// copying 15 s into a run on an A40 VM's NVMe with a cold page cache, while the first answer's rows
    /// queued behind it (a 4-row verify 124-184 ms instead of 23). These reads ignore that advice and run
    /// on threads of their own (<see cref="RunReaders"/>). Throws <see cref="OperationCanceledException"/>
    /// when <paramref name="cancel"/> fires, and the read's exception when one fails (the destination is
    /// then partly written).
    /// </summary>
    public unsafe bool TryCopyMapped(IntPtr pointer, long bytes, IntPtr destination, int threads,
        CancellationToken cancel = default)
    {
        if (bytes <= 0 || destination == IntPtr.Zero || !TryResolveMapped(pointer, bytes, out GgufFile file, out long offset))
            return false;
        const int Chunk = 8 << 20;
        long pieces = (bytes + Chunk - 1) / Chunk, next = -1;
        SafeFileHandle[] handles = file.ReadHandles();
        RunReaders((int)Math.Clamp(pieces, 1, Math.Max(1, threads)), worker =>
        {
            SafeFileHandle handle = handles[worker % ReadHandlePoolSize];
            for (long piece; (piece = Interlocked.Increment(ref next)) < pieces && !cancel.IsCancellationRequested;)
            {
                long at = piece * Chunk, end = Math.Min(bytes, at + Chunk);
                while (at < end)
                {
                    int got = RandomAccess.Read(handle, new Span<byte>((void*)(destination + (nint)at), (int)(end - at)), offset + at);
                    if (got <= 0)
                        throw new EndOfStreamException($"{file._path}: {end - at} bytes short at offset {offset + at}.");
                    at += got;
                }
            }
        });
        cancel.ThrowIfCancellationRequested();
        return true;
    }

    /// <summary>
    /// <see cref="TryCopyMapped"/> for many ranges at once (a group of experts): every range resolved to its file first (false,
    /// nothing read, where one lies in no view), then all of them read in pieces of up to 4 MB by up to <paramref name="threads"/>
    /// readers pulling the next piece, so a group of small experts keeps as many reads in flight as one large table. Throws the
    /// read's exception when one fails (the destinations are then partly written).
    /// </summary>
    public unsafe bool TryCopyMappedRanges(IReadOnlyList<(IntPtr Source, long Bytes, IntPtr Destination)> ranges, int threads)
    {
        const long Chunk = 4L << 20;
        var pieces = new List<(GgufFile File, long Offset, IntPtr Destination, int Bytes)>();
        foreach (var (source, bytes, destination) in ranges)
        {
            if (bytes <= 0) continue;
            if (destination == IntPtr.Zero || !TryResolveMapped(source, bytes, out GgufFile file, out long offset))
                return false;
            for (long at = 0; at < bytes; at += Chunk)
                pieces.Add((file, offset + at, destination + (nint)at, (int)Math.Min(Chunk, bytes - at)));
        }
        if (pieces.Count == 0) return true;
        long next = -1;
        RunReaders((int)Math.Clamp(pieces.Count, 1, Math.Max(1, threads)), worker =>
        {
            for (long i; (i = Interlocked.Increment(ref next)) < pieces.Count;)
            {
                var (file, offset, destination, bytes) = pieces[(int)i];
                SafeFileHandle handle = file.ReadHandles()[worker % ReadHandlePoolSize];
                for (int at = 0; at < bytes;)
                {
                    int got = RandomAccess.Read(handle, new Span<byte>((void*)(destination + at), bytes - at), offset + at);
                    if (got <= 0)
                        throw new EndOfStreamException($"{file._path}: {bytes - at} bytes short at offset {offset + at}.");
                    at += got;
                }
            }
        });
        return true;
    }

    /// <summary>
    /// Read <paramref name="byteCount"/> bytes of <paramref name="tensorInfo"/>'s data, from <paramref name="byteOffset"/>
    /// bytes into it, to <paramref name="destination"/> with positional reads on reader <paramref name="worker"/>'s handle:
    /// safe beside other readers of this file (the stream reads, <see cref="ReadTensorDataToNative"/> among them, move the
    /// one stream's position and are not).
    /// </summary>
    public unsafe void ReadTensorBytesAt(GgufTensorInfo tensorInfo, long byteOffset, IntPtr destination, long byteCount, int worker = 0)
    {
        ArgumentNullException.ThrowIfNull(tensorInfo);
        GgufFile owner = OwnerOf(tensorInfo);
        if (!ReferenceEquals(owner, this))
        {
            owner.ReadTensorBytesAt(tensorInfo, byteOffset, destination, byteCount, worker);
            return;
        }
        if (destination == IntPtr.Zero || byteOffset < 0 || byteCount < 0 || byteOffset + byteCount > GetTensorByteCount(tensorInfo))
            throw new ArgumentOutOfRangeException(nameof(byteCount), $"'{tensorInfo.Name}': {byteCount} bytes at {byteOffset} are not inside the tensor.");
        SafeFileHandle handle = ReadHandles()[Math.Abs(worker) % ReadHandlePoolSize];
        long at = 0, offset = DataOffset + (long)tensorInfo.Offset + byteOffset;
        while (at < byteCount)
        {
            int got = RandomAccess.Read(handle, new Span<byte>((void*)(destination + (nint)at), (int)Math.Min(byteCount - at, 1 << 30)), offset + at);
            if (got <= 0)
                throw new EndOfStreamException($"{_path}: {byteCount - at} bytes short at offset {offset + at}.");
            at += got;
        }
    }

    /// <summary>
    /// Run <paramref name="body"/> for workers 0..<paramref name="workers"/>-1 on threads of their own (the
    /// caller runs worker 0) and return when all have; the first failure is rethrown. Storage readers block
    /// for most of their time: run as thread-pool work they hold the pool's threads, and a decode step's
    /// parallel row reads (Qwen3.8 Flash Next's PLE rows) then ran on the step's own thread, one fault
    /// after another, behind them.
    /// </summary>
    public static void RunReaders(int workers, Action<int> body)
    {
        ArgumentNullException.ThrowIfNull(body);
        if (workers <= 1)
        {
            body(0);
            return;
        }
        System.Runtime.ExceptionServices.ExceptionDispatchInfo? failure = null;
        void Run(int worker)
        {
            try { body(worker); }
            catch (Exception e) { Interlocked.CompareExchange(ref failure, System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(e), null); }
        }
        var threads = new Thread[workers - 1];
        for (int i = 0; i < threads.Length; i++)
        {
            int worker = i + 1;
            threads[i] = new Thread(() => Run(worker), 256 * 1024) { IsBackground = true, Name = "gguf-reader" };
            threads[i].Start();
        }
        Run(0);
        foreach (Thread thread in threads)
            thread.Join();
        failure?.Throw();
    }

    /// <summary>Default reader count for warming: one per pooled handle. The readers mostly wait on
    /// storage, so the count does not follow the CPU quota (a 32-core VM with a 13.6-CPU cgroup
    /// reports 14 processors); more requests in flight pay off on network storage, and an NVMe
    /// queue is deeper than this.</summary>
    public static int DefaultWarmThreads()
    {
        if (int.TryParse(Environment.GetEnvironmentVariable("TS_GGUF_PREFAULT_THREADS"), out int requested) && requested > 0)
            return Math.Min(requested, ReadHandlePoolSize);
        return ReadHandlePoolSize;
    }
}
