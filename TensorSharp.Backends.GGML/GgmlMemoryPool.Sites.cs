// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text;

namespace TensorSharp.GGML
{
    /// <summary>One caller's share of the GGML host pools (<see cref="GgmlBasicOps.HostPoolSites"/>): the blocks it holds now, how
    /// many of their bytes are resident (Linux; -1 elsewhere), and what it was handed in all since tracing began.</summary>
    public readonly record struct GgmlHostPoolSite(string Site, long OutstandingBytes, int OutstandingBlocks, long ResidentBytes,
        long AllocatedBytes, long Allocations);

    internal sealed partial class GgmlMemoryPool
    {
        // Diagnostics for the validation hosts only (stage S9's host-memory attribution): every block handed out while tracing is on
        // is charged to the first frames of its caller outside the GGML backend and the tensor types. Off, nothing is recorded and
        // Allocate / Free pay one volatile read. Blocks are process-unique (each its own mapping or heap block), so one registry
        // serves every pool.
        private static volatile bool s_traceSites;
        private static readonly object s_siteLock = new();
        private static readonly Dictionary<IntPtr, (string Site, long Bytes)> s_blockSite = new();
        private static readonly Dictionary<string, long[]> s_siteTotals = new(StringComparer.Ordinal);   // outstanding, blocks, allocated, count
        // The caller a freed block was last handed out to, while the pool holds it for reuse (its row of "held for reuse").
        private static readonly Dictionary<IntPtr, string> s_heldSite = new();

        internal static bool TraceSites
        {
            get => s_traceSites;
            set => s_traceSites = value;
        }

        private static void ChargeSite(IntPtr ptr, long bytes)
        {
            string site = CallerSite();
            lock (s_siteLock)
            {
                if (s_blockSite.Remove(ptr, out var old)) Uncharge(old.Site, old.Bytes);
                s_heldSite.Remove(ptr);
                s_blockSite[ptr] = (site, bytes);
                if (!s_siteTotals.TryGetValue(site, out long[] t)) s_siteTotals[site] = t = new long[4];
                t[0] += bytes;
                t[1]++;
                t[2] += bytes;
                t[3]++;
            }
        }

        private static void ReleaseSite(IntPtr ptr)
        {
            lock (s_siteLock)
                if (s_blockSite.Remove(ptr, out var old))
                {
                    Uncharge(old.Site, old.Bytes);
                    s_heldSite[ptr] = old.Site;
                }
        }

        private static void Uncharge(string site, long bytes)
        {
            if (!s_siteTotals.TryGetValue(site, out long[] t)) return;
            t[0] -= bytes;
            t[1]--;
        }

        /// <summary>The first three frames of the caller outside the GGML backend, the tensor and storage types and the runtime.</summary>
        private static string CallerSite()
        {
            var trace = new StackTrace(2, false);
            var site = new StringBuilder(160);
            int kept = 0;
            for (int i = 0; i < trace.FrameCount && kept < 3; i++)
            {
                var method = trace.GetFrame(i)?.GetMethod();
                Type type = method?.DeclaringType;
                if (type == null) continue;
                string ns = type.Namespace ?? "";
                if (ns.StartsWith("TensorSharp.GGML", StringComparison.Ordinal) || ns == "TensorSharp" || ns.StartsWith("System", StringComparison.Ordinal))
                    continue;
                if (kept++ > 0) site.Append(" < ");
                Type outer = type;
                while (outer.DeclaringType != null) outer = outer.DeclaringType;
                site.Append(outer.Name).Append('.').Append(method.Name);
            }
            return kept == 0 ? "(no caller frame)" : site.ToString();
        }

        /// <summary>Every traced caller's share now, the largest first; <paramref name="resident"/> counts each block's resident
        /// pages (pagemap, Linux), and rows "(held for reuse) caller" give the pools' retained blocks by the caller each was last handed out to.</summary>
        internal static List<GgmlHostPoolSite> Sites(bool resident)
        {
            var blocks = new List<(string Site, IntPtr Ptr, long Bytes)>();
            var totals = new Dictionary<string, long[]>(StringComparer.Ordinal);
            lock (s_siteLock)
            {
                foreach (var kv in s_siteTotals) totals[kv.Key] = (long[])kv.Value.Clone();
                if (resident)
                    foreach (var kv in s_blockSite) blocks.Add((kv.Value.Site, kv.Key, kv.Value.Bytes));
            }
            var residentBy = new Dictionary<string, long>(StringComparer.Ordinal);
            bool canCount = resident && OperatingSystem.IsLinux();
            using System.IO.FileStream pagemap = canCount
                ? new System.IO.FileStream("/proc/self/pagemap", System.IO.FileMode.Open, System.IO.FileAccess.Read, System.IO.FileShare.Read, 1 << 16)
                : null;
            byte[] buffer = canCount ? new byte[64 * 1024 - 64] : null;   // a small object: the sampler adds nothing to the large heap
            if (canCount)
                foreach (var (site, ptr, bytes) in blocks)
                    residentBy[site] = residentBy.GetValueOrDefault(site) + ResidentBytes(pagemap, buffer, ptr, bytes);
            var list = new List<GgmlHostPoolSite>(totals.Count + 1);
            foreach (var kv in totals)
                list.Add(new GgmlHostPoolSite(kv.Key, kv.Value[0], (int)kv.Value[1], canCount ? residentBy.GetValueOrDefault(kv.Key) : -1,
                    kv.Value[2], kv.Value[3]));
            // The retained blocks of every live pool (not charged: they belong to no caller until handed out again), by the caller
            // each was last handed out to.
            var heldBy = new Dictionary<string, long[]>(StringComparer.Ordinal);   // bytes, blocks, resident
            lock (s_pools)
                foreach (WeakReference<GgmlMemoryPool> w in s_pools)
                {
                    if (!w.TryGetTarget(out GgmlMemoryPool pool)) continue;
                    var held = new List<PoolBlock>();
                    lock (pool._lock)
                    {
                        held.AddRange(pool._available);
                        held.AddRange(pool._budgeted);
                    }
                    foreach (PoolBlock b in held)
                    {
                        string origin;
                        lock (s_siteLock) origin = s_heldSite.TryGetValue(b.Ptr, out string site) ? site : "(untraced)";
                        if (!heldBy.TryGetValue(origin, out long[] t)) heldBy[origin] = t = new long[3];
                        t[0] += (long)b.Size;
                        t[1]++;
                        if (canCount) t[2] += ResidentBytes(pagemap, buffer, b.Ptr, (long)b.Size);
                    }
                }
            foreach (var kv in heldBy)
                list.Add(new GgmlHostPoolSite("(held for reuse) " + kv.Key, kv.Value[0], (int)kv.Value[1], canCount ? kv.Value[2] : -1, 0, 0));
            list.Sort((a, b) => b.ResidentBytes != a.ResidentBytes ? b.ResidentBytes.CompareTo(a.ResidentBytes)
                : b.OutstandingBytes.CompareTo(a.OutstandingBytes));
            return list;
        }

        /// <summary>The block's pages that hold memory of the process: present and mapped by it alone (/proc/self/pagemap bits 63
        /// and 56). A page read after it was given back maps the shared zero page, which is present but no memory of the process
        /// (mincore counts it; RSS does not).</summary>
        private static long ResidentBytes(System.IO.FileStream pagemap, byte[] buffer, IntPtr ptr, long bytes)
        {
            const long page = 4096;
            long start = (long)ptr & ~(page - 1), end = (long)ptr + bytes;
            long pages = (end - start + page - 1) / page, resident = 0;
            pagemap.Position = start / page * 8;
            while (pages > 0)
            {
                int want = (int)Math.Min(pages * 8, buffer.Length), read = 0;
                while (read < want)
                {
                    int n = pagemap.Read(buffer, read, want - read);
                    if (n <= 0) return -1;
                    read += n;
                }
                for (int at = 0; at < want; at += 8)
                {
                    ulong bits = BitConverter.ToUInt64(buffer, at);
                    if ((bits >> 63 & 1) != 0 && (bits >> 56 & 1) != 0) resident++;
                }
                pages -= want / 8;
            }
            return resident * page;
        }
    }
}
