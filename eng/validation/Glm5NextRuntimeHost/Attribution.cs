// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Stage S9's host-memory attribution (docs/design/glm53flash-unified.md, D57), on with GLM5NEXT_HOST_ATTRIBUTION=1 (this validation
// tool only; nothing of the shipped hosts reads it): every GGML host-pool block charged to its caller (GgmlBasicOps.TraceHostPoolSites),
// the GC's allocation ticks by type, and the composition of the process at its resident-memory peak (sampled every 200 ms). The
// SIGUSR1 handler prints them after the [gcinfo] line.
using System.Diagnostics.Tracing;
using System.Globalization;
using System.Runtime.InteropServices;
using TensorSharp.GGML;

internal static class Attribution
{
    private static AllocationTicks? s_ticks;
    private static Thread? s_sampler;
    private static readonly object s_peakLock = new();
    private static string s_peak = "[poolpeak] (no sample yet)";
    private static long s_peakRss;

    public static bool On { get; private set; }

    public static void Start()
    {
        On = true;
        GgmlBasicOps.TraceHostPoolSites(true);
        s_ticks = new AllocationTicks();
        if (OperatingSystem.IsLinux())
        {
            s_sampler = new Thread(Sample) { IsBackground = true, Name = "rss-peak-sampler", Priority = ThreadPriority.BelowNormal };
            s_sampler.Start();
        }
    }

    /// <summary>The process's resident memory every 200 ms; at each new peak (16 MiB past the last), what the GGML host pools and
    /// the GC hold then.</summary>
    private static void Sample()
    {
        while (true)
        {
            Thread.Sleep(200);
            try
            {
                Dictionary<string, long> status = Status();
                long rss = status.GetValueOrDefault("VmRSS");
                if (rss < s_peakRss + (16L << 20)) continue;
                GCMemoryInfo gc = GC.GetGCMemoryInfo();
                List<GgmlHostPoolSite> sites = GgmlBasicOps.HostPoolSites(resident: true);
                long poolResident = 0, poolOutstanding = 0;
                foreach (GgmlHostPoolSite s in sites)
                {
                    poolResident += Math.Max(0, s.ResidentBytes);
                    poolOutstanding += s.OutstandingBytes;
                }
                string text = $"[poolpeak] at {DateTime.UtcNow:HH:mm:ss.f} VmRSS {Mib(rss)} RssAnon {Mib(status.GetValueOrDefault("RssAnon"))} " +
                    $"RssFile {Mib(status.GetValueOrDefault("RssFile"))} RssShmem {Mib(status.GetValueOrDefault("RssShmem"))} MiB; " +
                    $"GC heap {Mib(gc.HeapSizeBytes)} committed {Mib(gc.TotalCommittedBytes)} MiB; pool resident {Mib(poolResident)} of " +
                    $"{Mib(poolOutstanding)} MiB (outstanding + held); {Malloc()}\n" + Graphs().Replace("[graphs]", "[poolpeak] graphs") + "\n" +
                    SiteLines("[poolpeak]", sites, 14);
                lock (s_peakLock)
                {
                    s_peakRss = rss;
                    s_peak = text;
                }
            }
            catch (Exception ex)
            {
                lock (s_peakLock) s_peak = $"[poolpeak] sampler failed: {ex.GetType().Name}: {ex.Message}";
                return;
            }
        }
    }

    private static Dictionary<string, long> Status()
    {
        var values = new Dictionary<string, long>(StringComparer.Ordinal);
        foreach (string line in File.ReadAllLines("/proc/self/status"))
        {
            int colon = line.IndexOf(':');
            if (colon <= 0 || !line.EndsWith(" kB", StringComparison.Ordinal)) continue;
            if (long.TryParse(line.AsSpan(colon + 1, line.Length - colon - 4).Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out long kib))
                values[line[..colon]] = kib * 1024;
        }
        return values;
    }

    /// <summary>The lines the SIGUSR1 handler prints after [gcinfo]: the pools by caller now (resident first), the composition at
    /// the resident peak, and the GC's sampled allocations by type.</summary>
    public static string Report()
    {
        List<GgmlHostPoolSite> now = GgmlBasicOps.HostPoolSites(resident: OperatingSystem.IsLinux());
        string peak;
        lock (s_peakLock) peak = s_peak;
        var byChurn = new List<GgmlHostPoolSite>(now);
        byChurn.Sort((a, b) => b.AllocatedBytes.CompareTo(a.AllocatedBytes));
        return SiteLines("[poolsites]", now, 20) + "\n" + SiteLines("[poolchurn]", byChurn, 12) + "\n" + $"[mallinfo] {Malloc()}; {Arenas()}\n" + Graphs() + "\n" + CudaGraphs() + "\n" + peak + "\n" +
               (s_ticks?.Report() ?? "[gcalloc] (not listening)");
    }

    private static string SiteLines(string tag, List<GgmlHostPoolSite> sites, int top)
    {
        var lines = new List<string>();
        for (int i = 0; i < sites.Count && lines.Count < top; i++)
        {
            GgmlHostPoolSite s = sites[i];
            if (s.OutstandingBytes == 0 && s.AllocatedBytes == 0) continue;
            lines.Add($"{tag} {Mib(s.ResidentBytes)} resident / {Mib(s.OutstandingBytes)} held MiB in {s.OutstandingBlocks} blocks; " +
                      $"handed out {Mib(s.AllocatedBytes)} MiB in {s.Allocations}: {s.Site}");
        }
        return string.Join("\n", lines);
    }

    private static string Mib(long bytes) => bytes < 0 ? "?" : (bytes / 1048576.0).ToString("F0", CultureInfo.InvariantCulture);

    /// <summary>glibc's malloc totals (mallinfo2, glibc 2.33+): the native heap of every arena (brk and the threads' mmapped
    /// heaps), the large blocks mmapped on their own, what is in use and what the arenas hold free.</summary>
    private static string Malloc()
    {
        if (!OperatingSystem.IsLinux()) return "malloc n/a";
        try
        {
            MallInfo2 m = mallinfo2();
            return $"malloc arenas {Mib((long)m.arena)} MiB, mmapped blocks {Mib((long)m.hblkhd)} MiB in {m.hblks}, in use " +
                   $"{Mib((long)m.uordblks)} MiB, free in arenas {Mib((long)m.fordblks)} MiB";
        }
        catch (Exception ex) when (ex is EntryPointNotFoundException or DllNotFoundException)
        {
            return "malloc n/a (" + ex.GetType().Name + ")";
        }
    }

    /// <summary>glibc's arenas (malloc_info's heaps: the main arena and one a group of threads), their bytes in use and held.</summary>
    private static string Arenas()
    {
        if (!OperatingSystem.IsLinux()) return "arenas n/a";
        try
        {
            IntPtr stream = open_memstream(out IntPtr buffer, out nuint size);
            if (stream == IntPtr.Zero) return "arenas n/a (open_memstream)";
            int ok = malloc_info(0, stream);
            fclose(stream);
            string xml = Marshal.PtrToStringUTF8(buffer, checked((int)size)) ?? "";
            free(buffer);
            if (ok != 0) return "arenas n/a (malloc_info)";
            int heaps = System.Text.RegularExpressions.Regex.Matches(xml, "<heap nr=").Count;
            var current = System.Text.RegularExpressions.Regex.Matches(xml, "<system type=\"current\" size=\"(\\d+)\"/>");
            // (The last "current" is the process's total over the heaps.)
            return $"{heaps} arenas" + (current.Count > 0 ? $", system bytes {Mib(long.Parse(current[^1].Groups[1].Value))} MiB" : "");
        }
        catch (Exception ex) when (ex is EntryPointNotFoundException or DllNotFoundException)
        {
            return "arenas n/a (" + ex.GetType().Name + ")";
        }
    }

    /// <summary>The GGML graphs alive by device: count, node slots (their contexts about 2 x 368 bytes a slot), replayable
    /// (a CUDA graph instance each once it replays on ggml_cuda).</summary>
    private static string Graphs()
    {
        var parts = new List<string>();
        long graphs = 0, slots = 0, replayable = 0, built = 0;
        var census = GgmlBasicOps.LiveGraphCensus();
        for (int r = 0; r < census.Length; r++)
        {
            built += census[r].Built;
            if (census[r].Graphs == 0) continue;
            graphs += census[r].Graphs;
            slots += census[r].NodeSlots;
            replayable += census[r].Replayable;
            parts.Add($"device {r}: {census[r].Graphs} graphs ({census[r].Replayable} replayable), {census[r].NodeSlots} slots");
        }
        return $"[graphs] {graphs} alive ({replayable} replayable), {slots} node slots, contexts ~{Mib(slots * 2 * 368)} MiB, {built} built in all; " +
               string.Join("; ", parts);
    }

    /// <summary>ggml-cuda's graph table (records by a run's first node), read while the server is idle (the SIGUSR1 report).</summary>
    private static string CudaGraphs()
        => GgmlBasicOps.CudaGraphCensus() is { } c
            ? $"[cudagraphs] {c.Records} records ({c.Enabled} enabled), node properties {Mib(c.Bytes)} MiB, {c.Instances} CUDA graph instances"
            : "[cudagraphs] n/a";

    [DllImport("libc", EntryPoint = "open_memstream")]
    private static extern IntPtr open_memstream(out IntPtr buffer, out nuint size);

    [DllImport("libc", EntryPoint = "malloc_info")]
    private static extern int malloc_info(int options, IntPtr stream);

    [DllImport("libc", EntryPoint = "fclose")]
    private static extern int fclose(IntPtr stream);

    [DllImport("libc", EntryPoint = "free")]
    private static extern void free(IntPtr pointer);

    [StructLayout(LayoutKind.Sequential)]
    private struct MallInfo2
    {
        public nuint arena, ordblks, smblks, hblks, hblkhd, usmblks, fsmblks, uordblks, fordblks, keepcost;
    }

    [DllImport("libc", EntryPoint = "mallinfo2")]
    private static extern MallInfo2 mallinfo2();

    /// <summary>The runtime's GC AllocationTick events (one about every 100 KB a heap allocates; each large object its own), summed
    /// by type and heap kind: what the process allocates, not what it keeps.</summary>
    private sealed class AllocationTicks : EventListener
    {
        private readonly object _lock = new();
        private readonly Dictionary<string, (long Bytes, long Ticks, long Largest)> _byType = new(StringComparer.Ordinal);
        private long _bytes;

        protected override void OnEventSourceCreated(EventSource source)
        {
            if (source.Name == "Microsoft-Windows-DotNETRuntime")
                EnableEvents(source, EventLevel.Verbose, (EventKeywords)0x1);   // GC
        }

        protected override void OnEventWritten(EventWrittenEventArgs e)
        {
            if (e.EventName == null || !e.EventName.StartsWith("GCAllocationTick", StringComparison.Ordinal) || e.Payload == null) return;
            long amount = 0, size = 0;
            string type = "?";
            uint kind = 0;
            for (int i = 0; i < e.Payload.Count && e.PayloadNames != null; i++)
                switch (e.PayloadNames[i])
                {
                    case "AllocationAmount64": amount = Convert.ToInt64(e.Payload[i], CultureInfo.InvariantCulture); break;
                    case "AllocationKind": kind = Convert.ToUInt32(e.Payload[i], CultureInfo.InvariantCulture); break;
                    case "TypeName": type = (e.Payload[i] as string ?? "?").TrimEnd('\0'); break;
                    case "ObjectSize": size = Convert.ToInt64(e.Payload[i], CultureInfo.InvariantCulture); break;
                }
            string key = $"{type} ({(kind == 1 ? "large" : kind == 2 ? "pinned" : "small")})";
            lock (_lock)
            {
                _bytes += amount;
                (long bytes, long ticks, long largest) = _byType.GetValueOrDefault(key);
                _byType[key] = (bytes + amount, ticks + 1, Math.Max(largest, size));
            }
        }

        public string Report()
        {
            List<KeyValuePair<string, (long Bytes, long Ticks, long Largest)>> rows;
            long total;
            lock (_lock)
            {
                rows = new(_byType);
                total = _bytes;
            }
            rows.Sort((a, b) => b.Value.Bytes.CompareTo(a.Value.Bytes));
            var lines = new List<string>
            {
                $"[gcalloc] sampled {Mib(total)} MiB since start (GC.GetTotalAllocatedBytes {Mib(GC.GetTotalAllocatedBytes(false))} MiB); " +
                $"collections gen0 {GC.CollectionCount(0)} gen1 {GC.CollectionCount(1)} gen2 {GC.CollectionCount(2)}",
            };
            for (int i = 0; i < rows.Count && i < 15; i++)
                lines.Add($"[gcalloc] {Mib(rows[i].Value.Bytes)} MiB in {rows[i].Value.Ticks} ticks, largest object " +
                          $"{rows[i].Value.Largest / 1024} KiB: {rows[i].Key}");
            return string.Join("\n", lines);
        }
    }
}
