// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// What every family shares for the radix prefix cache's model contract
// (TensorSharp.Runtime.Scheduling.PrefixCache.IPrefixCacheModel, DESIGN §6): a
// decode-graph reset counter and the spare-memory query. Neither changes what a
// model does; both only report.
using System;
using System.Diagnostics;
using System.Threading;
using TensorSharp.GGML;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace TensorSharp.Models
{
    public abstract partial class ModelBase
    {
        private long _decodeGraphResets;

        /// <summary>
        /// How many times this model dropped its captured decode graphs (a
        /// <c>GgmlBasicOps.*Reset*DecodeCache</c> group, or a native release that
        /// drops every cached graph). One count per reset, however many native
        /// caches it clears. A release that disposes a holder has reset every
        /// running request's graphs; the prefix cache batches releases so this stays
        /// at most one per batch (DEC-24), and gate BG-11 watches it.
        /// </summary>
        public long DecodeGraphResets => Interlocked.Read(ref _decodeGraphResets);

        /// <summary>Record one decode-graph reset (see <see cref="DecodeGraphResets"/>).</summary>
        protected void CountDecodeGraphReset() => Interlocked.Increment(ref _decodeGraphResets);

        /// <summary>
        /// <see cref="IPrefixCacheModel.QuerySpareBytes"/> for a model on this backend:
        /// the device classes report the measured device budget's spare (the same query
        /// <c>ResolvePrefillReservationLength</c> trims against), host K/V reports the
        /// process's available memory past its working set and a reserve, and page
        /// counts are the block pool's business. -1 when unknown.
        /// </summary>
        /// <remarks>
        /// The device classes stay -1 on direct CUDA (<see cref="BackendType.Cuda"/>; GpuMemoryBudget does not cover it), on
        /// purpose: the prefix tree fixes its byte caps from this spare once, when the engine starts (a single payload past half
        /// of it cannot survive publication, PrefixTree.ResolveOptionCaps), and on a 24 GB card that is about 2 GB, so the only
        /// 47K-token conversation (3.3 GB of Qwen3.8-27B K/V) would be evicted at every publish. There the model bounds the
        /// device itself, from measured memory: the deficit below its headroom, which the tree evicts by
        /// (QueryHostMemoryDeficitBytes), and the room each slot allocation makes (StandardDecoderModel.EnsureDeviceRoom).
        /// </remarks>
        protected long QueryPrefixCacheSpareBytes(ResourceClass cls)
        {
            switch (cls)
            {
                case ResourceClass.DeviceKv:
                case ResourceClass.StateSnapshot:
                case ResourceClass.NativeSlot:
                    return GpuMemoryBudget.TryGetReservationSpareBytes(_backend, out long spare) ? Math.Max(0, spare) : -1;
                case ResourceClass.HostKv:
                    return ClampToHostSpare(HostSpareBytes());
                default:
                    return -1;
            }
        }

        /// <summary>Every class's <see cref="QueryPrefixCacheSpareBytes(ResourceClass)"/> (<paramref name="perClass"/>[i] for
        /// class i), the device classes from one query of the device's free memory, which they share.</summary>
        protected void QueryPrefixCacheSpareBytes(long[] perClass)
        {
            long device = 0;
            bool asked = false;
            for (int i = 0; i < perClass.Length; i++)
            {
                var cls = (ResourceClass)i;
                if (cls is not (ResourceClass.DeviceKv or ResourceClass.StateSnapshot or ResourceClass.NativeSlot))
                    perClass[i] = QueryPrefixCacheSpareBytes(cls);
                else
                {
                    if (!asked) device = QueryPrefixCacheSpareBytes(cls);
                    asked = true;
                    perClass[i] = device;
                }
            }
        }

        /// <summary>
        /// <see cref="IPrefixCacheModel.QueryHostMemoryDeficitBytes"/>: on a Mac, how far what macOS can
        /// give without compressing has fallen below what it should keep (<see cref="UnifiedMemorySpareBytes"/>),
        /// or how far the device is from room for one more request (<see cref="DeviceMemoryDeficitBytes"/>),
        /// whichever is more; 0 when neither.
        /// </summary>
        public long QueryHostMemoryDeficitBytes()
        {
            long? spare = HostMemorySpare();
            long host = spare is long s && s < 0 ? -s : 0;
            return Math.Max(host, DeviceMemoryDeficitBytes());
        }

        /// <summary><see cref="IPrefixCacheModel.ToleratedMemoryDeficitBytes"/>: half of what a Mac's reserve holds
        /// (<see cref="UnifiedMemoryReserveBytes"/>), while the device itself has room. The reserve is where macOS is left
        /// alone, not where it starts to compress: with Qwen4-35B-A3B's 30 GB wired a 48 GB Mac is 0-4 GB below it all day.
        /// 0 where the device is what is short: that room is needed now.</summary>
        public long ToleratedMemoryDeficitBytes()
            => HostMemorySpare() is long spare && spare < 0 && DeviceMemoryDeficitBytes() <= 0 ? UnifiedMemoryReserveBytes() / 2 : 0;

        /// <summary>Tests stand in for the host's spare memory (<see cref="UnifiedMemorySpareBytes"/>; null: not measured), so
        /// what a test's prefix cache keeps does not depend on what else the machine runs.</summary>
        internal Func<long?> HostMemorySpareForTests { get; set; }

        /// <summary>Tests: the host's spare memory for the models a flow constructs and queries (<see cref="HostMemorySpareForTests"/>
        /// wins), so a test opts its own engines into a memory-pressure path without touching another test's.</summary>
        internal static readonly System.Threading.AsyncLocal<Func<long?>> HostMemorySpareOnFlowForTests = new();

        /// <summary>The test assembly's stand-in for the host's spare memory, below the per-model and per-flow ones: set once
        /// before any test runs (<see cref="UseHostMemorySpareDefaultForTests"/>), never changed afterwards, null in a product
        /// process. On a Mac the prefix cache evicts retained turns whenever what macOS can give falls below its reserve
        /// (<see cref="UnifiedMemorySpareBytes"/>), so every test asserting a follow-up's reuse failed whenever another program
        /// held the memory ("the machine is 192 MiB short of memory; evicted ..., kept 0 MiB").</summary>
        internal static Func<long?> HostMemorySpareDefaultForTests { get; private set; }

        /// <summary>Sets <see cref="HostMemorySpareDefaultForTests"/>; a second call is refused (the default is not a knob tests
        /// turn: a test that needs the pressure path sets the per-model or per-flow stand-in).</summary>
        internal static void UseHostMemorySpareDefaultForTests(Func<long?> spare)
        {
            ArgumentNullException.ThrowIfNull(spare);
            if (HostMemorySpareDefaultForTests != null)
                throw new InvalidOperationException("The tests' host-memory default is set once, before any test runs.");
            HostMemorySpareDefaultForTests = spare;
        }

        /// <summary>The host's spare memory as the prefix cache weighs it: a test's stand-in (the model's, its flow's, the test
        /// assembly's), else what macOS can give beyond its reserve; null where not measured.</summary>
        private long? HostMemorySpare()
        {
            Func<long?> stand = HostMemorySpareForTests ?? HostMemorySpareOnFlowForTests.Value ?? HostMemorySpareDefaultForTests;
            return stand != null ? stand()
                : OperatingSystem.IsMacOS() || OperatingSystem.IsMacCatalyst() ? UnifiedMemorySpareBytes() : null;
        }

        /// <summary>
        /// Bytes the device is short of room for one more request's state beside a headroom, which the prefix
        /// cache then evicts from retained state; 0 by default. The host figure alone cannot see this on a Mac
        /// whose weights are mapped: their clean file pages count as available, so a model whose GPU working
        /// set was full never reported a deficit.
        /// </summary>
        protected virtual long DeviceMemoryDeficitBytes() => 0;

        /// <summary>The larger of these and 15% of RAM is what <see cref="UnifiedMemorySpareBytes"/> leaves to
        /// macOS and other programs.</summary>
        protected const long UnifiedMemoryMinReserveBytes = 7_000_000_000L;

        private static long UnifiedMemoryReserveBytes()
            => Math.Max(UnifiedMemoryMinReserveBytes, GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / 100 * 15);

        /// <summary>
        /// Apple silicon has one memory for the GPU and everything else, and what the GPU reads is
        /// wired, so retained K/V there comes out of the machine itself; past what macOS can give, it
        /// compresses and swaps and every step slows down. Qwen3.8-27B on MLX on a 48 GB Mac: sixteen
        /// retained conversations (each sized for the whole context) took the server past 34 GB, and
        /// decode fell from 25 to 7-12 tok/s. This is what macOS can give without compressing
        /// (<see cref="GgmlBasicOps.HostAvailableMemoryBytes"/>: free and purgeable pages and the clean
        /// file cache) less the larger of 7 GB and 15% of RAM - the rule the Qwen4Exp expert tiers are
        /// planned by. Negative when the machine is already short; null where it is not measured
        /// (the native query reports -1 off Apple).
        /// </summary>
        protected static long? UnifiedMemorySpareBytes()
        {
            try
            {
                long available = GgmlBasicOps.HostAvailableMemoryBytes();
                long ram = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
                if (available < 0 || ram <= 0) return null;
                return available - UnifiedMemoryReserveBytes();
            }
            catch (DllNotFoundException) { return null; }
            catch (EntryPointNotFoundException) { return null; }
        }

        /// <summary>A host spare figure (-1 unknown) bounded by the host's spare memory (<see cref="HostMemorySpare"/>: on macOS
        /// what it can give beyond its reserve, or a test's stand-in).</summary>
        private long ClampToHostSpare(long spare)
        {
            if (HostMemorySpare() is not long mac) return spare;
            mac = Math.Max(0, mac);
            return spare < 0 ? mac : Math.Min(spare, mac);
        }

        /// <summary>
        /// The capability record of a family with no end states (class P parity, MuseGlimmer, Nemotron,
        /// HunyuanDense; DESIGN §6.2-§6.4.3): its pages as the model serves them today — A1 host slabs where
        /// it restores snapshots across sequences, A2 model-paged storage where its batched paged forward is
        /// available — the window its pooled path is capped at, and the primary cache as a resident payload.
        /// Tree mode uses only the storage and truncation operations available on this instance.
        /// </summary>
        protected PrefixCacheCapabilities PageFamilyCapabilities(FamilyClass familyClass, TruncationKind truncation,
            int truncationParameter = 0, bool pagesNeedStateAtEnd = false, bool reuseAcrossMediaSpan = false)
        {
            bool a1 = SupportsKVStateSnapshot && SupportsCrossSequenceKvReuse;
            // Model-paged attention rows do not contain the recurrent state required
            // at a restorable boundary. Those families must use complete host slabs.
            // Nothing writes model-paged rows while the batched path is switched off
            // (--no-continuous-batching).
            bool a2 = !pagesNeedStateAtEnd
                && !TensorSharp.Runtime.Scheduling.ExecutionOptions.FromEnvironment().BatchedPathDisabled
                && this is TensorSharp.Runtime.Scheduling.IBatchedPagedModel paged && paged.BatchedForwardAvailable;
            PageSupport pages = a1 && a2 ? PageSupport.Both : a1 ? PageSupport.A1HostSlab : a2 ? PageSupport.A2ModelPaged : PageSupport.None;
            return new PrefixCacheCapabilities
            {
                Class = familyClass,
                NamespaceFingerprint = KVStateFingerprint,
                EndState = EndStateSupport.None,
                PrimaryResident = true,
                Truncation = SupportsKVCacheTruncation ? truncation : TruncationKind.None,
                TruncationParameter = truncationParameter,
                TruncationGranularity = Math.Max(1, KVCacheTruncationGranularity),
                RewindCapTokens = 16,
                Pages = pages,
                PagesNeedStateAtEnd = pagesNeedStateAtEnd,
                PageWindowTokens = MaxReusablePrefixTokens == int.MaxValue ? 0 : MaxReusablePrefixTokens,
                ReuseAcrossMediaSpan = reuseAcrossMediaSpan && SupportsReuseAcrossMediaSpan,
                MediaSteps = MediaStepPolicy,
            };
        }

        /// <summary>Host headroom by the rule the Qwen 3.5 holder pool already applies: the GC's
        /// available-memory limit, less the process working set and a reserve. -1 when unknown.</summary>
        private static long HostSpareBytes()
        {
            try
            {
                long available = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
                if (available <= 0) return -1;
                long reserve = Math.Max(GpuMemoryBudget.MinHeadroomBytes, available / 16);
                return Math.Max(0, available - Math.Min(available, ProcessWorkingSetBytes()) - reserve);
            }
            catch (InvalidOperationException) { return -1; }
            catch (System.ComponentModel.Win32Exception) { return -1; }
            catch (NotSupportedException) { return -1; }
        }

        /// <summary>
        /// The process's resident bytes. On Linux from /proc/self/statm's resident pages, what Process.WorkingSet64 reports
        /// there: that property reads the whole process's information, every thread's stat file included, and the prefix
        /// cache asks at every eviction pass (a request's end, each checkpoint). In a CLI serving Qwen3.8-27B on CUDA the
        /// reading took 1.5-1.7 ms of the 1.6-1.9 ms each pass did, at the end of every request, which the next one waited for;
        /// read from the file, 0.1-0.16 ms. Elsewhere, or if the file is unreadable, the property.
        /// </summary>
        private static long ProcessWorkingSetBytes()
        {
            if (OperatingSystem.IsLinux())
            {
                try
                {
                    // "size resident shared text lib data dt", in pages.
                    string statm = System.IO.File.ReadAllText("/proc/self/statm");
                    string[] fields = statm.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                    if (fields.Length > 1 && long.TryParse(fields[1], System.Globalization.NumberStyles.None,
                            System.Globalization.CultureInfo.InvariantCulture, out long pages))
                        return pages * Environment.SystemPageSize;
                }
                catch (System.IO.IOException) { }
                catch (UnauthorizedAccessException) { }
            }
            using var process = Process.GetCurrentProcess();
            return process.WorkingSet64;
        }
    }
}
