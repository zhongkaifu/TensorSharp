// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using System.Linq;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;
using Xunit;
using static InferenceWeb.Tests.HostExpertGroupedStreamTests;

namespace InferenceWeb.Tests;

/// <summary>
/// The page locks a prompt-width host-expert stream takes on CUDA (host_pin_range: cudaHostRegister on the expert stacks'
/// host bytes) go with the memory they lock. A model's Dispose gives them back before its mapping goes: all of them when it
/// is the process's last GGML model (TSGgml_ClearHostBufferCache), its own while another model is live
/// (TSGgml_ReleaseHostRanges over its mappings and buffers). A lock left behind outlives its pages: the driver keeps it for
/// addresses a later mapping reuses, whose next copy fails with cudaErrorInvalidValue, and its bytes stay charged to the
/// process's pin budget.
/// </summary>
public sealed class HostPinLifetimeTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"ts-host-pins-{Guid.NewGuid():N}");
    private readonly Xunit.Abstractions.ITestOutputHelper _output;

    public HostPinLifetimeTests(Xunit.Abstractions.ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        MoeCpuOffloadConfig.Reset();
        try { Directory.Delete(_dir, true); } catch (IOException) { }
    }

    /// <summary>More rows than the stream threshold (128): the offloaded layers run on the device with their experts
    /// streamed, and locked, rather than on the host.</summary>
    private static readonly int[] Prompt = Enumerable.Range(0, 160).Select(i => 1 + (i * 37) % 250).ToArray();

    private string Fixture()
    {
        // Layers 2 and 3 keep their experts on the host (--n-cpu-moe 2).
        MoeCpuOffloadConfig.SetLayers(2);
        return new Qwen35MoeSyntheticModelBuilder { Layers = 4 }.Write(Path.Combine(_dir, "q35-moe.gguf"));
    }

    private static Qwen35RuntimeModel Load(string path) => new(path, BackendType.GgmlCuda);

    /// <summary>The prompt on an empty cache, then two greedy decode steps; returns every step's logits.</summary>
    private static float[][] Generate(ModelBase model)
    {
        model.ResetKVCache();
        var steps = new float[3][];
        steps[0] = (float[])model.ForwardRefill(Prompt).Clone();
        for (int i = 1; i < steps.Length; i++)
        {
            float[] last = steps[i - 1];
            int token = Array.IndexOf(last, last.Max());
            steps[i] = (float[])model.Forward(new[] { token }).Clone();
        }
        foreach (float[] logits in steps)
            Assert.All(logits, v => Assert.True(float.IsFinite(v)));
        return steps;
    }

    private static void AssertSameSteps(float[][] expected, float[][] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i]);
    }

    /// <summary>An owner's release unlocks the pages of its stacks, also the page a lock starts on before a stack's first
    /// byte (a buffer the owner allocated is not page-aligned the way a mapping is): the locked bytes come back to what they
    /// were.</summary>
    [CudaFact(GgmlBackend = BackendType.GgmlCuda, HostPageLocks = true)]
    public void ReleasingAStacksBytesUnlocksEveryPageItsStreamLocked()
    {
        _ = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
        var (x, ids, w) = Routes(4);
        long before = GgmlBasicOps.HostPinnedBytes();
        var gate = new NativeStack(Stack(Q8_0, Hidden, Ff, Experts, 1), offset: 1000);
        var up = new NativeStack(Stack(Q8_0, Hidden, Ff, Experts, 2), offset: 1000);
        var down = new NativeStack(Stack(Q8_0, Ff, Hidden, Experts, 3), offset: 1000);
        try
        {
            Run(Q8_0, gate, up, down, x, ids, w, 0f, -1);
            long locked = GgmlBasicOps.HostPinnedBytes() - before;
            Assert.True(locked >= (long)gate.Length + up.Length + down.Length, $"the stream locked {locked} bytes of its stacks");
        }
        finally
        {
            gate.Dispose();
            up.Dispose();
            down.Dispose();
        }
        Assert.Equal(before, GgmlBasicOps.HostPinnedBytes());
    }

    /// <summary>
    /// The bytes of the process's anonymous memory in [<paramref name="start"/>, + <paramref name="bytes"/>) (/proc/self/smaps:
    /// the mappings there, their Anonymous pages): a file mapping's pages the kernel copied, which a file mapping holds none of
    /// until something copies them.
    /// </summary>
    internal static long AnonymousBytesIn(IntPtr start, long bytes)
    {
        long lo = start.ToInt64(), hi = lo + bytes, anonymous = 0;
        bool inside = false;
        foreach (string line in File.ReadLines("/proc/self/smaps"))
        {
            int dash = line.IndexOf('-'), space = line.IndexOf(' ');
            if (dash > 0 && space > dash
                && long.TryParse(line.AsSpan(0, dash), System.Globalization.NumberStyles.HexNumber, null, out long s)
                && long.TryParse(line.AsSpan(dash + 1, space - dash - 1), System.Globalization.NumberStyles.HexNumber, null, out long e))
            {
                inside = e > lo && s < hi;
                continue;
            }
            if (inside && line.StartsWith("Anonymous:", StringComparison.Ordinal))
                anonymous += long.Parse(line.Substring(10).Trim().Split(' ')[0]) * 1024;
        }
        return anonymous;
    }

    /// <summary>
    /// A lock on a model file's pages costs no memory it does not count, and gives back what it costs. Where the driver locks
    /// the file's pages in place nothing is copied; where it locks no read-only mapping (NVIDIA 595 on Linux 6.8: the mapping
    /// is remapped private and writable, tsg_host_mapping.h) the kernel copies every page it locks into anonymous memory, which
    /// must be no more than the locked bytes the budget counts, and must go when the lock does, the mapping still there.
    /// </summary>
    [CudaFact(GgmlBackend = BackendType.GgmlCuda, HostPageLocks = true)]
    public void AStreamsLockOnAFileCopiesNoMoreThanItCountsAndGivesItBack()
    {
        _ = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
        var (x, ids, w) = Routes(4);
        long before = GgmlBasicOps.HostPinnedBytes();
        using var gate = new NativeStack(Stack(Q8_0, Hidden, Ff, Experts, 1), Path.Combine(_dir, "gate.bin"), 1000);
        using var up = new NativeStack(Stack(Q8_0, Hidden, Ff, Experts, 2), Path.Combine(_dir, "up.bin"), 1000);
        using var down = new NativeStack(Stack(Q8_0, Ff, Hidden, Experts, 3), Path.Combine(_dir, "down.bin"), 1000);
        var stacks = new[] { gate, up, down };
        Run(Q8_0, gate, up, down, x, ids, w, 0f, -1);
        long locked = GgmlBasicOps.HostPinnedBytes() - before;
        long copied = stacks.Sum(t => AnonymousBytesIn(t.Data, t.Length));
        Assert.True(locked >= (long)gate.Length + up.Length + down.Length, $"the stream locked {locked} bytes of its stacks");
        Assert.True(copied <= locked, $"locking {locked} bytes of the files' pages copied {copied} bytes");
        GgmlBasicOps.ReleaseHostRanges(stacks.Select(t => (t.Data, (long)t.Length)).ToArray(), Array.Empty<IntPtr>());
        Assert.Equal(before, GgmlBasicOps.HostPinnedBytes());
        Assert.Equal(0, stacks.Sum(t => AnonymousBytesIn(t.Data, t.Length)));
    }

    /// <summary>The same for direct CUDA's locks on a model file's mapping (<see cref="TensorSharp.Cuda.CudaHostPins"/>, a
    /// load's host experts and a trade's outgoing ones): the copies are no more than the locked bytes, and go with them.
    /// TS_TEST_PIN_COPY_FILE (a model file) and TS_TEST_PIN_COPY_GIB measure the same on that much of a real file, written to
    /// the test output: the process's RssAnon / RssFile, the range's anonymous bytes and the cgroup's anon / file memory
    /// before, locked and given back, and the time the lock took.</summary>
    [CudaFact(HostPageLocks = true)]
    public unsafe void ADirectCudaLockOnAFileCopiesNoMoreThanItCountsAndGivesItBack()
    {
        using var allocator = new TensorSharp.Cuda.CudaAllocator(0);
        allocator.Context.MakeCurrent();
        string path = Environment.GetEnvironmentVariable("TS_TEST_PIN_COPY_FILE");
        byte[] bytes = null;
        long offset = 3000, length = 16 << 20;
        if (string.IsNullOrEmpty(path))
        {
            path = Path.Combine(_dir, "experts.bin");
            bytes = new byte[24 << 20];
            new Random(5).NextBytes(bytes);
            File.WriteAllBytes(path, bytes);
        }
        else
        {
            // From 1 MiB in, past a page boundary as an expert's range lies.
            offset = (1 << 20) + 3000;
            double gib = double.Parse(Environment.GetEnvironmentVariable("TS_TEST_PIN_COPY_GIB") ?? "4", System.Globalization.CultureInfo.InvariantCulture);
            length = Math.Min((long)(gib * (1L << 30)), new FileInfo(path).Length - offset - 4096);
        }
        using var file = System.IO.MemoryMappedFiles.MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0,
            System.IO.MemoryMappedFiles.MemoryMappedFileAccess.Read);
        using var view = file.CreateViewAccessor(0, 0, System.IO.MemoryMappedFiles.MemoryMappedFileAccess.Read);
        byte* p = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
        try
        {
            var start = (IntPtr)(p + view.PointerOffset + offset);
            // The file's bytes where the range starts, middle and ends, read through the file, not the mapping.
            long[] samples = { 0, length / 2, length - 4096 };
            byte[][] expected = samples.Select(at =>
            {
                var b = new byte[4096];
                using var h = File.OpenHandle(path);
                RandomAccess.Read(h, b, offset + at);
                return b;
            }).ToArray();
            bool ReadsTheFile() => bytes != null
                ? new ReadOnlySpan<byte>((void*)start, (int)length).SequenceEqual(bytes.AsSpan((int)offset, (int)length))
                : samples.Select((at, i) => new ReadOnlySpan<byte>((void*)(start + (nint)at), 4096).SequenceEqual(expected[i])).All(x => x);
            // Resident first, as a served model's experts are: what a lock costs beyond the page cache.
            long touched = 0;
            for (long at = 0; at < length; at += 4096) touched += System.Threading.Volatile.Read(ref ((byte*)start)[at]);
            string Memory(string when) => $"{when}: RssAnon {Status("RssAnon")} RssFile {Status("RssFile")} MiB, the range's anonymous "
                + $"{AnonymousBytesIn(start, length) >> 20} MiB, cgroup {CgroupMemory()}";
            _output.WriteLine($"{path}: {length / (double)(1L << 30):F2} GiB from offset {offset} (page sum {touched})");
            _output.WriteLine(Memory("resident"));
            long before = TensorSharp.Cuda.CudaHostPins.PinnedBytes;
            var pins = new TensorSharp.Cuda.CudaHostPins();
            try
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                Assert.True(pins.Pin(start, length), "the file range was not locked");
                sw.Stop();
                long locked = TensorSharp.Cuda.CudaHostPins.PinnedBytes - before;
                long copied = AnonymousBytesIn(start, length);
                _output.WriteLine(Memory($"locked {locked >> 20} MiB in {sw.Elapsed.TotalSeconds:F2} s "
                    + $"({sw.Elapsed.TotalSeconds / (locked / (double)(1L << 30)):F2} s/GiB)"));
                Assert.True(locked >= length, $"locked {locked} bytes for {length}");
                Assert.True(copied <= locked, $"locking {locked} bytes of the file's pages copied {copied} bytes");
                Assert.True(ReadsTheFile(), "the locked range no longer reads the file's bytes");
            }
            finally
            {
                pins.Dispose();
            }
            _output.WriteLine(Memory("given back"));
            Assert.Equal(before, TensorSharp.Cuda.CudaHostPins.PinnedBytes);
            Assert.Equal(0, AnonymousBytesIn(start, length));
            Assert.True(ReadsTheFile(), "the range given back no longer reads the file's bytes");
        }
        finally
        {
            view.SafeMemoryMappedViewHandle.ReleasePointer();
        }
    }

    /// <summary>A /proc/self/status size in MiB.</summary>
    private static long Status(string key)
    {
        foreach (string line in File.ReadLines("/proc/self/status"))
            if (line.StartsWith(key + ":", StringComparison.Ordinal))
                return long.Parse(line.Substring(key.Length + 1).Trim().Split(' ')[0]) / 1024;
        return -1;
    }

    /// <summary>The cgroup's anonymous and file memory (v1 total_rss / total_cache, v2 anon / file), for the output.</summary>
    private static string CgroupMemory()
    {
        foreach ((string stat, string anon, string cache) in new[]
                 { ("/sys/fs/cgroup/memory/memory.stat", "total_rss", "total_cache"), ("/sys/fs/cgroup/memory.stat", "anon", "file") })
        {
            if (!File.Exists(stat)) continue;
            long a = -1, c = -1;
            foreach (string line in File.ReadLines(stat))
            {
                string[] f = line.Split(' ');
                if (f.Length != 2) continue;
                if (f[0] == anon) a = long.Parse(f[1]);
                else if (f[0] == cache) c = long.Parse(f[1]);
            }
            return $"{anon} {a >> 20} MiB, {cache} {c >> 20} MiB";
        }
        return "unknown";
    }

    /// <summary>Load, generate, dispose, load again, generate: the model's locks are gone after each dispose, the reload
    /// locks what the first load locked and no more, and computes the same logits.</summary>
    [CudaFact(GgmlBackend = BackendType.GgmlCuda, HostPageLocks = true)]
    public void AReloadedModelLocksWhatTheFirstLoadLockedAndNoMore()
    {
        string path = Fixture();
        long before = GgmlBasicOps.HostPinnedBytes();
        float[][] first;
        long lockedFirst;
        using (var model = Load(path))
        {
            first = Generate(model);
            lockedFirst = GgmlBasicOps.HostPinnedBytes() - before;
        }
        Assert.True(lockedFirst > 0, "the prompt streamed no locked experts");
        long afterFirst = GgmlBasicOps.HostPinnedBytes();
        Assert.True(afterFirst <= before, $"{afterFirst - before} locked bytes outlived the model");

        float[][] second;
        long lockedSecond;
        using (var model = Load(path))
        {
            second = Generate(model);
            lockedSecond = GgmlBasicOps.HostPinnedBytes() - afterFirst;
        }
        Assert.Equal(lockedFirst, lockedSecond);
        Assert.True(GgmlBasicOps.HostPinnedBytes() <= afterFirst);
        AssertSameSteps(first, second);
    }

    /// <summary>A model disposed while another is live gives back its own locks and leaves the other's: the live model keeps
    /// generating what it generated, and a model loaded in the first one's place locks what it locked.</summary>
    [CudaFact(GgmlBackend = BackendType.GgmlCuda, HostPageLocks = true)]
    public void AModelDisposedBesideALiveOneGivesBackOnlyItsOwnLocks()
    {
        string path = Fixture();
        long before = GgmlBasicOps.HostPinnedBytes();
        using (var live = Load(path))
        {
            float[][] expected = Generate(live);
            long withLive = GgmlBasicOps.HostPinnedBytes();
            long lockedLive = withLive - before;
            Assert.True(lockedLive > 0, "the prompt streamed no locked experts");

            for (int round = 0; round < 2; round++)
            {
                using (var other = Load(path))
                {
                    AssertSameSteps(expected, Generate(other));
                    Assert.Equal(withLive + lockedLive, GgmlBasicOps.HostPinnedBytes());
                }
                Assert.Equal(withLive, GgmlBasicOps.HostPinnedBytes());
                AssertSameSteps(expected, Generate(live));
                Assert.Equal(withLive, GgmlBasicOps.HostPinnedBytes());
            }
        }
        Assert.True(GgmlBasicOps.HostPinnedBytes() <= before);
    }
}
