// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;

namespace TensorSharp.Runtime;

/// <summary>
/// How many of a background copy's readers run at a time, so that together they use about a given number of processors. What a
/// reader costs is not known beforehand: next to nothing while storage delivers (many are wanted, to keep its queue full), a
/// core while it copies out of the page cache or makes the kernel reclaim memory. So it is measured: each reader reports the
/// processor time its piece took, and a window later the number of readers is what would have used the budget. Fewer run
/// whenever they cost more than that, whatever the reason.
/// </summary>
/// <remarks>The processor time of all readers together is held to the budget, not each one's share of its own wall time: in a
/// container whose quota others use up, every thread's share falls because it is stopped, and readers added for that would
/// stop everyone longer.</remarks>
internal sealed partial class BackgroundReaders
{
    /// <summary>A window's shortest length: a few pieces of 8 MiB.</summary>
    internal const double WindowSeconds = 0.05;

    private readonly object _sync = new();
    private readonly double _cores;
    private readonly int _most;
    private readonly long _origin = Stopwatch.GetTimestamp();
    private int _running, _reports;
    private double _windowStart, _windowCpu;

    /// <param name="cores">The processors the readers may use together.</param>
    /// <param name="most">The readers there are.</param>
    public BackgroundReaders(double cores, int most)
    {
        _cores = Math.Max(0.25, cores);
        _most = Math.Max(1, most);
        Allowed = (int)Math.Clamp(Math.Floor(_cores), 1, _most);
    }

    /// <summary>The readers that may run now.</summary>
    internal int Allowed { get; private set; }

    /// <summary>Wait for a turn; throws where <paramref name="cancel"/> fires first.</summary>
    public void Enter(CancellationToken cancel)
    {
        lock (_sync)
        {
            while (_running >= Allowed)
            {
                cancel.ThrowIfCancellationRequested();
                Monitor.Wait(_sync, 50);
            }
            _running++;
        }
    }

    /// <summary>A reader's turn is over; its piece took <paramref name="cpuSeconds"/> of processor time.</summary>
    public void Leave(double cpuSeconds)
    {
        lock (_sync)
        {
            _running--;
            Report(cpuSeconds, Stopwatch.GetElapsedTime(_origin).TotalSeconds);
            Monitor.PulseAll(_sync);
        }
    }

    /// <summary>One piece done at <paramref name="now"/> (seconds since the start). A window closes once it has lasted
    /// <see cref="WindowSeconds"/> and every running reader could report; the number of readers changes by at most a factor of
    /// two a window.</summary>
    internal void Report(double cpuSeconds, double now)
    {
        _windowCpu += Math.Max(0, cpuSeconds);
        _reports++;
        double wall = now - _windowStart;
        if (wall < WindowSeconds || _reports < Allowed) return;
        double used = _windowCpu / wall;
        double wanted = used > 0 ? Allowed * _cores / used : _most;
        Allowed = (int)Math.Clamp(Math.Floor(wanted + 0.25), Math.Max(1, Allowed / 2), Math.Min(_most, Allowed * 2));
        _windowStart = now;
        _windowCpu = 0;
        _reports = 0;
    }

    /// <summary>The processor time the calling thread has used. Where the host is not asked (it is on Linux), the time that has
    /// passed: a piece then counts as busy all along, which keeps the readers at the budget's cores.</summary>
    internal static double ThreadCpuSeconds()
        => TellsThreadCpu && clock_gettime(ThreadCpuClock, out Timespec time) == 0
            ? time.Seconds + time.Nanoseconds * 1e-9
            : Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;

    private static readonly bool TellsThreadCpu = OperatingSystem.IsLinux() && Environment.Is64BitProcess;

    private const int ThreadCpuClock = 3; // CLOCK_THREAD_CPUTIME_ID (Linux)

    [StructLayout(LayoutKind.Sequential)]
    private struct Timespec
    {
        public long Seconds;
        public long Nanoseconds;
    }

    [LibraryImport("libc", EntryPoint = "clock_gettime")]
    private static partial int clock_gettime(int clock, out Timespec time);
}
