// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Threading;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// Where a start goes: the named phases between the process's start and the moment the host answers, each with the
    /// thread it ran on, its wall time and the processor time the whole process used meanwhile. The hosts print it once
    /// they are ready (and a model load prints its own part), so a slow start can be split from the log alone: which
    /// phases ran one after another, which ran beside each other, which computed (about one core or more busy) and which
    /// waited on a device or the disk (next to none).
    /// </summary>
    /// <remarks>
    /// Recording a phase costs two clock reads and one small allocation; the loaders record a few dozen a load, never one
    /// per tensor (per-tensor work is summed with <see cref="Add"/> and reported as one line under the phase that asked).
    /// </remarks>
    public static class StartupTimeline
    {
        /// <summary>One recorded phase.</summary>
        public sealed class Entry
        {
            internal Entry(string name, int depth, int threadId, string? threadName, double startMs, double startCpuMs)
            {
                Name = name;
                Depth = depth;
                ThreadId = threadId;
                ThreadName = threadName;
                StartMs = startMs;
                StartCpuMs = startCpuMs;
                DurationMs = double.NaN;
            }

            /// <summary>The phase's name.</summary>
            public string Name { get; }

            /// <summary>How many phases of the same thread enclose it.</summary>
            public int Depth { get; }

            /// <summary>The managed thread it ran on.</summary>
            public int ThreadId { get; }

            /// <summary>That thread's name, if it has one.</summary>
            public string? ThreadName { get; }

            /// <summary>Milliseconds from the process's start to the phase's.</summary>
            public double StartMs { get; }

            /// <summary>The phase's wall time; NaN while it runs.</summary>
            public double DurationMs { get; internal set; }

            /// <summary>Processor time the whole process used during the phase (every thread), in milliseconds.</summary>
            public double CpuMs { get; internal set; }

            /// <summary>Time its own thread spent compiling methods during the phase (the JIT), in milliseconds; NaN where
            /// the phase began and ended on different threads.</summary>
            public double JitMs { get; internal set; } = double.NaN;

            internal double StartJitMs { get; init; }

            /// <summary>A note the phase left when it ended (sizes, counts), or null.</summary>
            public string? Note { get; internal set; }

            internal double StartCpuMs { get; }

            /// <summary>Whether the phase has ended.</summary>
            public bool Ended => !double.IsNaN(DurationMs);
        }

        /// <summary>Ends its phase when disposed.</summary>
        public readonly struct Scope : IDisposable
        {
            private readonly Entry? _entry;

            internal Scope(Entry? entry) => _entry = entry;

            /// <summary>The phase, or null when recording is off.</summary>
            public Entry? Entry => _entry;

            /// <summary>Leave a note on the phase (sizes, counts); the last one stays.</summary>
            public void Note(string note)
            {
                if (_entry != null) _entry.Note = note;
            }

            /// <inheritdoc/>
            public void Dispose() => End(_entry);
        }

        /// <summary>Phases kept. Past it the oldest go: a process that loads models again and again records its newest load, not
        /// its first ones.</summary>
        internal const int MaxEntries = 4096;

        private static readonly object s_sync = new();
        private static readonly List<Entry> s_entries = new();
        private static Entry? s_first;                          // the first phase recorded; it stays the first when the list lets it go
        private static readonly Dictionary<string, (long Ticks, long Count, long Bytes)> s_sums = new(StringComparer.Ordinal);
        private static readonly long s_originTimestamp;
        private static readonly double s_originOffsetMs;

        [ThreadStatic] private static int t_depth;

        static StartupTimeline()
        {
            s_originTimestamp = Stopwatch.GetTimestamp();
            // The process started before this class did: the runtime's own start and whatever the host ran first.
            double before = 0;
            try
            {
                using Process self = Process.GetCurrentProcess();
                before = (DateTime.Now - self.StartTime).TotalMilliseconds;
            }
            catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException or System.ComponentModel.Win32Exception)
            {
                // No start time on this platform: the timeline then starts at its first phase.
            }
            // A clock that was set during the start, or a start time rounded up to its tick, must not move phases before zero.
            s_originOffsetMs = before is > 0 and < 600_000 ? before : 0;
        }

        /// <summary>Recording is on unless <c>TS_STARTUP_TIMELINE=0</c>.</summary>
        public static bool Enabled { get; set; } =
            !string.Equals(Environment.GetEnvironmentVariable("TS_STARTUP_TIMELINE"), "0", StringComparison.Ordinal);

        /// <summary>Milliseconds since the process started.</summary>
        public static double NowMs => s_originOffsetMs + Stopwatch.GetElapsedTime(s_originTimestamp).TotalMilliseconds;

        /// <summary>Begin phase <paramref name="name"/> on this thread; dispose the result where it ends.</summary>
        public static Scope Begin(string name)
        {
            if (!Enabled || string.IsNullOrEmpty(name))
                return default;
            Thread thread = Thread.CurrentThread;
            var entry = new Entry(name, t_depth, thread.ManagedThreadId, thread.Name, NowMs, ProcessCpuMs()) { StartJitMs = ThreadJitMs() };
            Keep(entry);
            t_depth++;
            return new Scope(entry);
        }

        private static void Keep(Entry entry)
        {
            lock (s_sync)
            {
                s_first ??= entry;
                if (s_entries.Count >= MaxEntries)
                    s_entries.RemoveRange(0, MaxEntries / 4);
                s_entries.Add(entry);
            }
        }

        /// <summary>
        /// Record a phase that began before the timeline could see it and ends now: the time before the host's first line,
        /// from <paramref name="startMs"/> (milliseconds since the process started) to this call.
        /// </summary>
        public static void RecordSince(string name, double startMs)
        {
            if (!Enabled || string.IsNullOrEmpty(name))
                return;
            Thread thread = Thread.CurrentThread;
            double now = NowMs;
            var entry = new Entry(name, t_depth, thread.ManagedThreadId, thread.Name, Math.Min(startMs, now), 0)
            {
                DurationMs = Math.Max(0, now - startMs),
                CpuMs = startMs <= 0 ? ProcessCpuMs() : double.NaN,
            };
            Keep(entry);
        }

        [ThreadStatic] private static double t_lapMs;
        [ThreadStatic] private static double t_lapCpuMs;
        [ThreadStatic] private static double t_lapJitMs;
        [ThreadStatic] private static bool t_lapStarted;

        /// <summary>Start this thread's laps here (see <see cref="Lap"/>).</summary>
        public static void LapStart()
        {
            if (!Enabled)
                return;
            t_lapMs = NowMs;
            t_lapCpuMs = ProcessCpuMs();
            t_lapJitMs = ThreadJitMs();
            t_lapStarted = true;
        }

        /// <summary>
        /// Record the stretch of straight-line code that ends here as phase <paramref name="name"/>: from this thread's
        /// previous lap (or <see cref="LapStart"/>; on a thread with neither, from the process's start) to now. The next
        /// lap starts here.
        /// </summary>
        public static void Lap(string name, string? note = null)
        {
            if (!Enabled || string.IsNullOrEmpty(name))
                return;
            Thread thread = Thread.CurrentThread;
            double now = NowMs, cpu = ProcessCpuMs(), jit = ThreadJitMs();
            double start = t_lapStarted ? t_lapMs : 0, startCpu = t_lapStarted ? t_lapCpuMs : 0;
            var entry = new Entry(name, t_depth, thread.ManagedThreadId, thread.Name, start, startCpu)
            {
                DurationMs = Math.Max(0, now - start),
                CpuMs = cpu - startCpu,
                // (A thread's first lap starts with the thread: all it compiled so far.)
                JitMs = jit - (t_lapStarted ? t_lapJitMs : 0),
                Note = note,
            };
            Keep(entry);
            t_lapMs = now;
            t_lapCpuMs = cpu;
            t_lapJitMs = jit;
            t_lapStarted = true;
        }

        /// <summary>A point in time (a phase of no length): "listening".</summary>
        public static void Mark(string name)
        {
            if (!Enabled || string.IsNullOrEmpty(name))
                return;
            Thread thread = Thread.CurrentThread;
            var entry = new Entry(name, t_depth, thread.ManagedThreadId, thread.Name, NowMs, 0) { DurationMs = 0, CpuMs = 0 };
            Keep(entry);
        }

        /// <summary>
        /// Add to the running sum named <paramref name="name"/>: work done many times inside a phase (reading a tensor,
        /// converting it, writing it to the device), reported as one line. <paramref name="startTimestamp"/> is a
        /// <see cref="Stopwatch.GetTimestamp"/> taken before the work.
        /// </summary>
        public static void Add(string name, long startTimestamp, long bytes = 0)
        {
            if (!Enabled)
                return;
            long ticks = Stopwatch.GetTimestamp() - startTimestamp;
            lock (s_sync)
            {
                s_sums.TryGetValue(name, out var sum);
                s_sums[name] = (sum.Ticks + ticks, sum.Count + 1, sum.Bytes + bytes);
            }
        }

        /// <summary>The sums recorded so far: name, milliseconds, calls, bytes.</summary>
        public static IReadOnlyList<(string Name, double Ms, long Count, long Bytes)> Sums()
        {
            var list = new List<(string, double, long, long)>();
            lock (s_sync)
            {
                foreach (var kv in s_sums)
                    list.Add((kv.Key, kv.Value.Ticks * 1000.0 / Stopwatch.Frequency, kv.Value.Count, kv.Value.Bytes));
            }
            list.Sort((a, b) => string.CompareOrdinal(a.Item1, b.Item1));
            return list;
        }

        /// <summary>Every phase recorded so far (the newest <see cref="MaxEntries"/>), in the order they began.</summary>
        public static IReadOnlyList<Entry> Snapshot()
        {
            lock (s_sync)
                return s_entries.ToArray();
        }

        /// <summary>Forget everything recorded (tests).</summary>
        public static void Reset()
        {
            lock (s_sync)
            {
                s_entries.Clear();
                s_first = null;
                s_sums.Clear();
            }
            t_depth = 0;
        }

        /// <summary>
        /// The phases that began at or after <paramref name="sinceMs"/>, one a line, indented by nesting: start (ms since
        /// the process started), wall time, the cores the process kept busy meanwhile, the thread when it is not the first
        /// phase's, the time that thread spent compiling methods (jit, ms), the name and its note. Then the sums, the JIT's
        /// and the collector's share.
        /// </summary>
        public static string Format(double sinceMs = 0, bool withSums = true)
        {
            Entry[] entries;
            Entry? first;
            lock (s_sync)
            {
                entries = s_entries.ToArray();
                first = s_first;
            }
            // In the order they began (a lap is recorded where it ends, after the phases that began inside it); phases that
            // began together keep the order they were recorded in, so a phase comes before the ones it encloses.
            var order = new int[entries.Length];
            for (int i = 0; i < order.Length; i++) order[i] = i;
            Array.Sort(order, (a, b) =>
            {
                int byStart = entries[a].StartMs.CompareTo(entries[b].StartMs);
                if (byStart != 0) return byStart;
                // A lap and the scope it sits in can begin on the same clock read: the shallower one first.
                int byDepth = entries[a].ThreadId == entries[b].ThreadId ? entries[a].Depth.CompareTo(entries[b].Depth) : 0;
                return byDepth != 0 ? byDepth : a.CompareTo(b);
            });
            var sorted = new Entry[entries.Length];
            for (int i = 0; i < order.Length; i++) sorted[i] = entries[order[i]];
            entries = sorted;
            var sb = new StringBuilder();
            CultureInfo inv = CultureInfo.InvariantCulture;
            int firstThread = first?.ThreadId ?? 0;
            string? firstName = first?.ThreadName;
            foreach (Entry e in entries)
            {
                if (e.StartMs < sinceMs)
                    continue;
                sb.Append("  +").Append(e.StartMs.ToString("F0", inv).PadLeft(7)).Append(" ms ");
                sb.Append(e.Ended ? e.DurationMs.ToString("F0", inv).PadLeft(7) + " ms" : "  (running)");
                if (e.Ended && e.DurationMs >= 20 && !double.IsNaN(e.CpuMs))
                    sb.Append("  cpu ").Append((e.CpuMs / e.DurationMs).ToString("F1", inv));
                else
                    sb.Append("         ");
                // What of the phase its own thread spent in the JIT, where that is worth a column.
                if (e.Ended && !double.IsNaN(e.JitMs) && e.JitMs >= 5)
                    sb.Append("  jit ").Append(e.JitMs.ToString("F0", inv).PadLeft(5));
                else
                    sb.Append("           ");
                sb.Append("  ").Append(' ', e.Depth * 2).Append(e.Name);
                // (The runtime gives an ended thread's number to a later one, so a thread with a name of its own is another one.)
                if (e.ThreadId != firstThread || (!string.IsNullOrEmpty(e.ThreadName) && e.ThreadName != firstName))
                    sb.Append(" [").Append(string.IsNullOrEmpty(e.ThreadName) ? "thread " + e.ThreadId.ToString(inv) : e.ThreadName).Append(']');
                if (!string.IsNullOrEmpty(e.Note))
                    sb.Append(": ").Append(e.Note);
                sb.Append('\n');
            }
            if (withSums)
            {
                foreach (var (name, ms, count, bytes) in Sums())
                {
                    sb.Append("  sum ").Append(ms.ToString("F0", inv).PadLeft(7)).Append(" ms  ").Append(name)
                        .Append(" (").Append(count.ToString(inv)).Append(count == 1 ? " call" : " calls");
                    if (bytes > 0)
                        sb.Append(", ").Append((bytes / (1024.0 * 1024.0)).ToString("F0", inv)).Append(" MiB");
                    sb.Append(")\n");
                }
                sb.Append("  jit ").Append(System.Runtime.JitInfo.GetCompilationTime().TotalMilliseconds.ToString("F0", inv).PadLeft(7))
                    .Append(" ms in ").Append(System.Runtime.JitInfo.GetCompiledMethodCount().ToString(inv)).Append(" methods (all threads); gc pauses ")
                    .Append(GC.GetTotalPauseDuration().TotalMilliseconds.ToString("F0", inv)).Append(" ms in ")
                    .Append((GC.CollectionCount(0)).ToString(inv)).Append(" collections; process cpu ")
                    .Append(ProcessCpuMs().ToString("F0", inv)).Append(" ms\n");
            }
            return sb.ToString().TrimEnd('\n');
        }

        private static void End(Entry? entry)
        {
            if (entry == null || entry.Ended)
                return;
            entry.CpuMs = ProcessCpuMs() - entry.StartCpuMs;
            entry.DurationMs = Math.Max(0, NowMs - entry.StartMs);
            if (Thread.CurrentThread.ManagedThreadId == entry.ThreadId)
            {
                entry.JitMs = ThreadJitMs() - entry.StartJitMs;
                if (t_depth > 0) t_depth--;
            }
        }

        /// <summary>Time this thread has spent compiling methods so far.</summary>
        private static double ThreadJitMs() => System.Runtime.JitInfo.GetCompilationTime(currentThread: true).TotalMilliseconds;

        private static double ProcessCpuMs()
        {
            try
            {
                return Environment.CpuUsage.TotalTime.TotalMilliseconds;
            }
            catch (Exception ex) when (ex is NotSupportedException or PlatformNotSupportedException or InvalidOperationException)
            {
                return double.NaN;
            }
        }
    }
}
