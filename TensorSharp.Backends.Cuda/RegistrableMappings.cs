// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace TensorSharp.Cuda
{
    /// <summary>
    /// Model-file mappings made registrable where the driver page-locks no read-only mapping. NVIDIA 595.112.07 on Linux 6.8
    /// refuses every read-only file mapping (a model file's view, <c>MemoryMappedFileAccess.Read</c>) with
    /// CUDA_ERROR_NOT_SUPPORTED, even with CU_MEMHOSTREGISTER_READ_ONLY, while anonymous memory and a writable private
    /// mapping of the same file register; the experts' copies then stayed pageable and a trade's outgoing expert could not be
    /// locked. <see cref="MakeRegistrable"/> remaps, in place, each read-only file mapping a range lies in as a writable
    /// private mapping of the same file at the same offset (the same bytes at the same addresses), which the driver registers
    /// read-only. Registering is copying there: the kernel unshares each page-cache page a long-term pin of a private mapping
    /// takes, so every locked page becomes a page of anonymous memory (measured on an A40 VM, 5 GiB locked in 64 MiB ranges:
    /// RssAnon and the mapping's Anonymous +5.00 GiB, 0.49 s/GiB to register, then 24.7 GB/s from it against 10.5 pageable
    /// from the page cache). Those are the locked bytes <see cref="CudaHostPins"/>' limit counts, and they go with their locks
    /// (<see cref="DropCopies"/>); the page cache's copies are no longer mapped and are reclaimed like any other, and pages not
    /// locked stay the page cache's. The whole mapping is remapped at once, so the process's mapping count does not grow with
    /// the ranges it registers, and without a commit charge (MAP_NORESERVE) - not at all where the kernel's overcommit is
    /// strict, which ignores that. A locked mapping, an anonymous one, a file that has gone or been replaced are left alone.
    /// The native side does the same for ggml's streams (tsg_host_mapping.h).
    /// </summary>
    internal static partial class RegistrableMappings
    {
        private static readonly object Sync = new();
        private static readonly Lazy<bool> OvercommitStrict = new(ReadOvercommitStrict);
        private static bool _logged;

        /// <summary>The mappings <see cref="RemapWritable"/> remapped, with their file's inode (under <see cref="Sync"/>): only
        /// their pages are copies <see cref="DropCopies"/> may drop.</summary>
        private static readonly List<(long Start, long End, ulong Inode)> Remapped = new();

        private const int ProtRead = 0x1, ProtWrite = 0x2, MapPrivate = 0x02, MapFixed = 0x10, MapNoReserve = 0x4000;
        private const int MadvDontNeed = 4;
        private const int AtEmptyPath = 0x1000;
        private const uint StatxIno = 0x100, StatxSize = 0x200;

        /// <summary>The advice a mapping's VmFlags name, given again to its replacement (asm-generic values, x86-64 and arm64).</summary>
        private static readonly (string Flag, int Advice)[] Advices =
        {
            ("rr", 1 /* MADV_RANDOM */), ("sr", 2 /* MADV_SEQUENTIAL */), ("hg", 14 /* MADV_HUGEPAGE */),
            ("nh", 15 /* MADV_NOHUGEPAGE */), ("dd", 16 /* MADV_DONTDUMP */), ("dc", 10 /* MADV_DONTFORK */),
        };

        /// <summary>Every read-only file mapping [<paramref name="start"/>, <paramref name="end"/>) lies in remapped as a writable
        /// private mapping of the same file (see the class summary); true when every byte of the range then lies in a writable
        /// mapping. Linux only.</summary>
        public static bool MakeRegistrable(long start, long end)
        {
            if (!OperatingSystem.IsLinux() || start >= end || OvercommitStrict.Value) return false;
            long page = Environment.SystemPageSize;
            start = start / page * page;
            end = (end + page - 1) / page * page;
            lock (Sync)
            {
                try
                {
                    long at = start;
                    foreach (Mapping m in MappingsOver(start, end))
                    {
                        if (m.Start > at) return false;   // a hole in the range
                        at = m.End;
                        if (!m.Writable && !RemapWritable(m)) return false;
                    }
                    return at >= end;
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException or DllNotFoundException or EntryPointNotFoundException)
                {
                    return false;
                }
            }
        }

        /// <summary>
        /// The copies a remapped mapping holds in <paramref name="ranges"/> (locks just given back) dropped, so the memory goes
        /// with the lock: the pages read from the file again. Only where a range still lies in a writable private mapping of the
        /// file <see cref="MakeRegistrable"/> remapped there (its addresses may since hold anonymous memory, which dropping
        /// would zero). Linux only.
        /// </summary>
        public static unsafe void DropCopies(IReadOnlyList<(long Start, long End)> ranges)
        {
            if (!OperatingSystem.IsLinux() || ranges.Count == 0) return;
            lock (Sync)
            {
                if (Remapped.Count == 0) return;
                try
                {
                    long lo = long.MaxValue, hi = long.MinValue;
                    foreach ((long s, long e) in ranges) { lo = Math.Min(lo, s); hi = Math.Max(hi, e); }
                    List<Mapping> now = MappingsOver(lo, hi);
                    foreach ((long s, long e) in ranges)
                    {
                        int owner = Remapped.FindIndex(r => r.Start <= s && e <= r.End);
                        if (owner < 0) continue;
                        long at = s;
                        foreach (Mapping m in now)
                        {
                            if (m.End <= at || m.Start >= e) continue;
                            if (m.Start > at || !m.Writable || m.Shared || m.Inode != Remapped[owner].Inode) break;
                            at = m.End;
                        }
                        if (at >= e) _ = Madvise((void*)s, (nuint)(e - s), MadvDontNeed);
                    }
                    // Remapped mappings no longer there (nothing of the file privately mapped in their place) are forgotten.
                    List<Mapping> all = MappingsOver(0, long.MaxValue);
                    Remapped.RemoveAll(r => !all.Exists(m => m.Start < r.End && r.Start < m.End && m.Inode == r.Inode && m.Writable && !m.Shared));
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException or DllNotFoundException or EntryPointNotFoundException)
                {
                }
            }
        }

        private readonly record struct Mapping(long Start, long End, long Offset, ulong Inode, bool Writable, bool Shared, string Path);

        /// <summary>The mappings of /proc/self/maps overlapping [<paramref name="start"/>, <paramref name="end"/>), in order.</summary>
        private static List<Mapping> MappingsOver(long start, long end)
        {
            var found = new List<Mapping>();
            foreach (string line in File.ReadLines("/proc/self/maps"))
            {
                // start-end perms offset dev inode [path]
                string[] f = line.Split(' ', 6, StringSplitOptions.RemoveEmptyEntries);
                if (f.Length < 5) continue;
                int dash = f[0].IndexOf('-');
                if (dash < 0) continue;
                long s = long.Parse(f[0].AsSpan(0, dash), NumberStyles.HexNumber, CultureInfo.InvariantCulture);
                long e = long.Parse(f[0].AsSpan(dash + 1), NumberStyles.HexNumber, CultureInfo.InvariantCulture);
                if (e <= start) continue;
                if (s >= end) break;
                found.Add(new Mapping(s, e, long.Parse(f[2], NumberStyles.HexNumber, CultureInfo.InvariantCulture),
                    ulong.Parse(f[4], CultureInfo.InvariantCulture), f[1].Length > 1 && f[1][1] == 'w', f[1].Length > 3 && f[1][3] == 's',
                    f.Length > 5 ? f[5].Trim() : ""));
            }
            return found;
        }

        /// <summary>The VmFlags of the mapping starting at <paramref name="start"/> (/proc/self/smaps), or null.</summary>
        private static HashSet<string> VmFlagsOf(long start)
        {
            bool inMapping = false;
            foreach (string line in File.ReadLines("/proc/self/smaps"))
            {
                int dash = line.IndexOf('-'), space = line.IndexOf(' ');
                if (dash > 0 && space > dash && long.TryParse(line.AsSpan(0, dash), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out long s))
                {
                    inMapping = s == start;
                    continue;
                }
                if (inMapping && line.StartsWith("VmFlags:", StringComparison.Ordinal))
                    return new HashSet<string>(line.Substring(8).Split(' ', StringSplitOptions.RemoveEmptyEntries), StringComparer.Ordinal);
            }
            return null;
        }

        /// <summary>A read-only file mapping remapped in place as a writable private mapping of the same file; false, with nothing
        /// changed, where it is not that file's or cannot be.</summary>
        private static unsafe bool RemapWritable(Mapping m)
        {
            if (m.Inode == 0 || !m.Path.StartsWith('/') || m.Path.EndsWith(" (deleted)", StringComparison.Ordinal)) return false;
            // Locked, I/O or special mappings keep what they are; the advice a mapping carries is given to its replacement.
            HashSet<string> flags = VmFlagsOf(m.Start);
            if (flags == null || flags.Contains("lo") || flags.Contains("io") || flags.Contains("pf") || flags.Contains("um") || flags.Contains("uw"))
                return false;
            long length = m.End - m.Start;
            using SafeFileHandle file = File.OpenHandle(m.Path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            int fd = (int)file.DangerousGetHandle();
            // The same file: its inode (an overlay's device number differs between the mapping and the path), its size, and the
            // bytes of the mapping's first and last pages.
            byte* statx = stackalloc byte[256];
            if (Statx(fd, "", AtEmptyPath, StatxIno | StatxSize, statx) != 0 || *(ulong*)(statx + 32) != m.Inode) return false;
            long size = (long)*(ulong*)(statx + 40);
            if (size <= m.Offset) return false;
            int page = Environment.SystemPageSize;
            var bytes = new byte[page];
            foreach (long at in new[] { 0L, length - page })
            {
                long fileAt = m.Offset + at;
                if (fileAt >= size) continue;
                int n = (int)Math.Min(page, size - fileAt);
                if (RandomAccess.Read(file, bytes.AsSpan(0, n), fileAt) != n
                    || !bytes.AsSpan(0, n).SequenceEqual(new ReadOnlySpan<byte>((void*)(m.Start + at), n)))
                    return false;
            }
            void* p = Mmap((void*)m.Start, (nuint)length, ProtRead | ProtWrite, MapPrivate | MapFixed | MapNoReserve, fd, m.Offset);
            if ((long)p != m.Start) return false;
            foreach ((string flag, int advice) in Advices)
                if (flags.Contains(flag)) _ = Madvise(p, (nuint)length, advice);
            Remapped.Add((m.Start, m.End, m.Inode));
            if (!_logged)
            {
                _logged = true;
                Console.Error.WriteLine($"[cuda] the driver page-locks no read-only mapping: {m.Path} ({length / (double)(1L << 30):F1} GiB) " +
                    "remapped as a private writable mapping of the same file, which it locks read-only; each locked page is copied into " +
                    "anonymous memory (counted as locked bytes, freed with its lock).");
            }
            return true;
        }

        private static bool ReadOvercommitStrict()
        {
            // vm.overcommit_memory = 2 (or unknown): MAP_NORESERVE is ignored there, so a remap would charge the whole mapping,
            // and a MAP_FIXED that fails to may already have unmapped what it replaces.
            try { return File.ReadAllText("/proc/sys/vm/overcommit_memory").Trim() == "2"; }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return true; }
        }

        [LibraryImport("libc", EntryPoint = "mmap", SetLastError = true)]
        private static unsafe partial void* Mmap(void* addr, nuint length, int prot, int flags, int fd, long offset);

        [LibraryImport("libc", EntryPoint = "madvise", SetLastError = true)]
        private static unsafe partial int Madvise(void* addr, nuint length, int advice);

        [LibraryImport("libc", EntryPoint = "statx", StringMarshalling = StringMarshalling.Utf8, SetLastError = true)]
        private static unsafe partial int Statx(int dirfd, string path, int flags, uint mask, byte* buffer);
    }
}
