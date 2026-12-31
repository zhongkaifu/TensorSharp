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
using System.IO;
using System.Linq;
using TensorSharp.GGML;
using TensorSharp.Runtime;
using static TensorSharp.Models.ExpertPlacementPlanner;

namespace TensorSharp.Models
{
    /// <summary>
    /// Where each layer's routed experts run on one GGML device whose memory cannot hold them all: whole trailing
    /// layers stay on the accelerator and the first ones run at a host seam (<see cref="GraphOp.MoeHostExperts"/>),
    /// or - with a routing profile from earlier loads - every layer runs at a seam and keeps its most-routed experts
    /// in an accelerator tier (ModelBase.ExpertTiers.cs). The budgets are <see cref="ExpertPlacementPlanner"/>'s,
    /// measured on Qwen 3.8 Flash Next. Explicit <c>--n-cpu-moe N</c> / <c>--cpu-moe</c> always win; a model that
    /// fits keeps every expert on the accelerator.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>Per layer: its routed experts run at a host seam. Null: the explicit flags decide.</summary>
        private bool[] _expertOnHost;

        /// <summary>What a draft model named for this load puts on the accelerator once attached after the plan (a
        /// DFlash drafter's weights and ring). An MTP head loads with the trunk and is counted with it.</summary>
        private protected long _pendingDraftBytes;

        /// <remarks>A family-block drafter's stages (layers past the stack's) keep their experts on the device whatever the
        /// placement: --cpu-moe names every layer, and the legacy engines keep the drafter resident.</remarks>
        private protected override bool IsExpertLayerOffloaded(int layer)
            => !(HasFamilyDrafter && layer >= Config.NumLayers)
               && (_expertOnHost == null ? MoeOffload.IsLayerOnCpu(layer)
                   : layer >= 0 && layer < _expertOnHost.Length && _expertOnHost[layer]);

        /// <summary>Tests: whether <paramref name="layer"/>'s routed experts run at a host seam.</summary>
        internal bool IsExpertLayerOffloadedForTests(int layer) => IsExpertLayerOffloaded(layer);

        /// <summary>Whether a host-only table the process can hold beside 6 GB more is copied into process memory on Linux
        /// (<see cref="StartHostWarm"/>: Flash Next's PLE table, whose warmed pages a memory cgroup's page cache dropped for the
        /// model's other files). A family whose tables are most of the host's memory keeps them mapped and warmed instead:
        /// a copy is memory nothing can reclaim.</summary>
        protected virtual bool CopiesHostOnlyTables => true;

        /// <remarks>Routed experts the explicit placement keeps in host memory weigh what a prompt chunk puts on their
        /// device: the whole stacks where the chunk stages them whole (weighed as nothing, V4.1's two offloaded layers left
        /// stage 0 no room for the 3.1 GB staging buffer of a 2048-row chunk), the staging bound where the chunk streams them a
        /// group of experts at a time (<see cref="StreamsHostExpertsInGroups"/>): weighed whole there, V4.1's 7.3 GB on stage 0
        /// moved a layer onto stage 1 of four A40s, whose 1.1 GB left fitted no second DSpark request's slot where the legacy
        /// served four at once.</remarks>
        protected override long LayerBalanceBytes(string tensorName, long residentBytes)
            => IsHostOnlyWeight(tensorName) ? 0
                : _gguf == null ? residentBytes : ExpertBalanceBytes(_gguf.Tensors, tensorName, residentBytes, _backend, MoeOffload);

        /// <summary>The bound of a group's stacks when a prompt chunk streams an offloaded layer's experts a group at a time
        /// (ggml_ops_moe.cpp, kGroupedStagingBytes).</summary>
        internal const long HostExpertGroupStagingBytes = 512L << 20;

        /// <summary>What a tensor of a checkpoint (<paramref name="tensors"/>) weighs in the layer balance under
        /// <paramref name="offload"/> on <paramref name="backend"/>: an offloaded expert stack whose layer streams its prompt chunks
        /// a group of experts at a time (moe_ffn_stream_grouped_impl's layouts: ggml_cuda or ggml_vulkan, separate gate and up
        /// stacks, no expert biases) weighs at most a third of <paramref name="stagingBytes"/> (a group's gate, up and down);
        /// every other tensor its <paramref name="residentBytes"/>.</summary>
        internal static long ExpertBalanceBytes(IReadOnlyDictionary<string, GgufTensorInfo> tensors, string tensorName, long residentBytes,
            BackendType backend, MoeCpuOffloadPolicy offload, long stagingBytes = HostExpertGroupStagingBytes)
        {
            if (!offload.IsOffloadedExpertWeightName(tensorName) || backend is not (BackendType.GgmlCuda or BackendType.GgmlVulkan)
                || !LayerSplitPlan.TryGetLayer(tensorName, out int layer))
                return residentBytes;
            string prefix = $"blk.{layer}.";
            bool grouped = tensors.ContainsKey(prefix + "ffn_gate_exps.weight") && tensors.ContainsKey(prefix + "ffn_up_exps.weight")
                && !tensors.ContainsKey(prefix + "ffn_gate_exps.bias") && !tensors.ContainsKey(prefix + "ffn_up_exps.bias")
                && !tensors.ContainsKey(prefix + "ffn_down_exps.bias");
            return grouped ? Math.Min(residentBytes, stagingBytes / 3) : residentBytes;
        }

        /// <summary>The drafter named for this load lands on the head's stage (<see cref="_pendingDraftBytes"/>).</summary>
        protected override long LastStageExtraBalanceBytes => _pendingDraftBytes;

        /// <summary>With host-served experts (offloaded or tiered layers) a 2048-token kernel warm-up routes to nearly every
        /// expert of every layer and streams them all (Qwen4ExpModel's rule): Flash Next's runtime warmed 2048 tokens in 638 s
        /// on an A40 with tiered experts. 64 rows stay on the tier path, whose graphs short prompts use.</summary>
        protected override int GgmlPrefillChunkWarmupLength
            => _expertOnHost != null && Array.IndexOf(_expertOnHost, true) >= 0 ? 64 : base.GgmlPrefillChunkWarmupLength;

        /// <summary>The experts each layer's accelerator tier holds (null: no tiers).</summary>
        private int[][] _placedTierExperts;

        private System.Threading.Tasks.Task _hostWarm;
        private System.Threading.CancellationTokenSource _hostWarmCancel;

        /// <summary>
        /// Read what the host serves into the page cache in the background (Qwen4ExpModel's rule): the file-backed host-only
        /// tables and the routed experts the host computes (outside the tiers), the most-routed first, within what the host
        /// can keep cached. On a network filesystem every uncached row or expert is a storage round trip inside a step (92-120
        /// ms on a geesefs mount). Not on Metal, which reads host experts explicitly into slots.
        /// TS_HOST_WARM_WAIT=1 returns from the load only once the warm is done.
        /// </summary>
        private void StartHostWarm()
        {
            if (_backend == BackendType.GgmlMetal || _gguf == null) return;
            long available = MappedTableWarm.HostMemoryAvailable();
            // The host experts packed into pinned host memory first, now (the direct engines' layout, TryPackHostExperts; an
            // unknown available memory packs, as the engine does); where the host cannot pin them, their file ranges are
            // page-locked after the warm instead (below).
            List<(IntPtr Pointer, long Bytes)> stacks = HostExpertRuns();
            bool packed = stacks.Count > 0
                && TryPackHostExperts(available, (l, e) => _placedTierExperts?[l] is { } tier && Array.IndexOf(tier, e) >= 0);
            if (available <= 0) return;
            // The copies or the locks take the same memory: what the warm reads and copies must leave them room. A cgroup's
            // available figure counts its reclaimable page cache, so the warm had filled it beside the locks: on a 62 GB cgroup
            // 46.5 GiB warmed beside 27.8 GB of locks, and a 16 GB card's 4K prompt took 15 s against the direct engine's 7.9
            // (which locks first, and then skipped the tables).
            IHostRangePinner pinner = stacks.Count > 0 && !packed ? _allocator as IHostRangePinner : null;
            long locked = 0;
            if (pinner != null || packed)
                foreach ((IntPtr _, long bytes) in stacks) locked += bytes;
            long room = available - MappedTableWarm.Headroom - locked;
            // The locks may take what the host has free less a reserve for the OS, the rest of the process and the page cache
            // the host-only tables are read through (the removed direct engines' rule): a fixed 60% of
            // the managed heap's limit had locked 26.6 of a 16 GB card's 37.6 GiB of host experts in a 62 GB cgroup, so a
            // third of every prompt's staging went through pageable copies (Qwen3.8 Flash Next UD-Q2_K_XL; the engine pins
            // all 35.8 GiB of its host experts there).
            long pinAllowance = available > HostPinReserve ? available - HostPinReserve : 0;
            var ranges = new List<(IntPtr Pointer, long Bytes)>();
            var copies = new List<QuantizedWeight>();
            long tableBytes = 0, expertBytes = 0, copyBytes = 0;
            int slices = 0;
            foreach (var (name, q) in _quantWeights)
            {
                if (!IsHostOnlyWeight(name) || !q.IsFileBacked || q.RawBytes > room) continue;
                // On Linux a table the process can hold beside 6 GB more is copied into process memory (the direct engines'
                // and Strata's rule): every token reads scattered rows of it, and a memory cgroup's page cache dropped the
                // warmed pages for the model's other files (Flash Next's 28.8 GB PLE table on an A40 with a 50 GB cgroup: a
                // 4K prompt 7.1 s against 2.1 s, 0.5 s against 0.13 for a short one). Elsewhere the pages are warmed. The copy
                // must leave room for the experts' page locks: beside 27.8 GB of them a 62 GB cgroup thrashed (a 16 GB card's 4K
                // prompt 93 s against 7.2), where the page cache gives the table's cold rows up instead.
                if (CopiesHostOnlyTables && OperatingSystem.IsLinux() && available - locked - copyBytes >= q.RawBytes + HostTableCopyHeadroom)
                {
                    copies.Add(q);
                    copyBytes += q.RawBytes;
                }
                else
                {
                    ranges.Add((q.Data, q.RawBytes));
                    tableBytes += q.RawBytes;
                }
                room -= q.RawBytes;
            }
            // Experts the locks fault in, or the copies read, are not read twice.
            foreach (var (pointer, bytes) in pinner != null || packed ? Array.Empty<(IntPtr, long)>() : HostServedExpertSlices())
            {
                if (bytes > room) break;
                ranges.Add((pointer, bytes));
                room -= bytes;
                expertBytes += bytes;
                slices++;
            }
            if (ranges.Count == 0 && copies.Count == 0 && pinner == null) return;
            int experts = slices / 3;
            string what = (tableBytes > 0 ? "the host-only tables" : "") + (tableBytes > 0 && experts > 0 ? " and " : "")
                + (experts > 0 ? $"{experts} host-served experts" : "");
            _hostWarmCancel = new System.Threading.CancellationTokenSource();
            var cancel = _hostWarmCancel.Token;
            GgufFile gguf = _gguf;
            string arch = Config.Architecture;
            _hostWarm = System.Threading.Tasks.Task.Run(() =>
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                try
                {
                    foreach (QuantizedWeight table in copies)
                    {
                        if (cancel.IsCancellationRequested) break;
                        CopyTableToProcessMemory(table, cancel, gguf);
                    }
                    if (copies.Count > 0 && !cancel.IsCancellationRequested)
                        Console.Error.WriteLine($"[{arch}] copied {copyBytes / (double)(1L << 30):F1} GiB of host-only tables into process memory in {sw.Elapsed.TotalSeconds:F1}s");
                    sw.Restart();
                    long read = ranges.Count == 0 ? 0 : gguf.WarmMappedRanges(ranges, GgufFile.DefaultWarmThreads(), cancel);
                    if (ranges.Count > 0 && !cancel.IsCancellationRequested)
                        Console.Error.WriteLine($"[{arch}] warmed {read / (double)(1L << 30):F1} GiB of {what} in {sw.Elapsed.TotalSeconds:F1}s");
                    // Then the stacks a prompt chunk stages experts from are page-locked (DMA-speed copies), off the
                    // request path: locking them as the first prompt arrived cost it 7 s on an A40 (80 GB of Flash Next).
                    if (pinner != null && !cancel.IsCancellationRequested)
                    {
                        sw.Restart();
                        _hostPins = pinner.PinHostRanges(stacks, pinAllowance, cancel);
                        Console.Error.WriteLine($"[{arch}] page-locked the offloaded experts' file ranges in {sw.Elapsed.TotalSeconds:F1}s");
                    }
                }
                catch (OperationCanceledException) { }
            });
            bool wait = Environment.GetEnvironmentVariable("TS_HOST_WARM_WAIT") == "1";
            if (copies.Count > 0)
                Console.WriteLine($"[{arch}] copying {copyBytes / (double)(1L << 30):F1} GiB of host-only tables into process memory " +
                    (wait ? "before serving" : "in the background (the first answers read them from the model files)"));
            if (ranges.Count > 0)
                Console.WriteLine($"[{arch}] warming {(tableBytes + expertBytes) / (double)(1L << 30):F1} GiB of {what} " +
                    (wait ? "before serving (TS_HOST_WARM_WAIT=1)" : "in the background (the first answers read the rest from the model files)"));
            if (wait) _hostWarm.Wait();
        }

        /// <summary>
        /// The token table's pages in memory once the warm-up is over, where the host reads a step's rows from the file's mapping
        /// (<see cref="ModelBase.Embedding(int[])"/>: the device shares the host's memory). The load's page-cache warm-up read them, but
        /// nothing had used them by then, so the system gives them up first when the warm-up's steps and caches ask for memory, and every
        /// row a request then embeds waits for the disk: Muse Glimmer 1.5 (0.74 GB of token rows) on an M5 Pro lost 0.9 ms of each
        /// 16-row verify to it. In the background, beside the first request. Not on a phone, whose memory the weights need.
        /// </summary>
        private void WarmTokenRows()
        {
            if (_backend is not (BackendType.GgmlMetal or BackendType.GgmlCpu) || _gguf == null || _hostWarm != null || !EmbedsOnThisNode
                || (OperatingSystem.IsIOS() && !OperatingSystem.IsMacCatalyst())
                || !_quantWeights.TryGetValue("token_embd.weight", out QuantizedWeight table) || !table.IsFileBacked || table.Data == IntPtr.Zero)
                return;
            _hostWarmCancel = new System.Threading.CancellationTokenSource();
            var cancel = _hostWarmCancel.Token;
            GgufFile gguf = _gguf;
            (IntPtr rows, long bytes) = (table.Data, table.RawBytes);
            _hostWarm = System.Threading.Tasks.Task.Run(() =>
            {
                TokenRowsRead = gguf.WarmMappedRanges([(rows, bytes)], GgufFile.DefaultWarmThreads(), cancel);
                MappedTableWarm.Touch(rows, bytes, cancel);
            }, cancel);
        }

        /// <summary>The bytes <see cref="WarmTokenRows"/> found in memory or read (tests).</summary>
        internal long TokenRowsRead { get; private set; }

        /// <summary>Host memory left beside the experts' page locks (the direct engines' HostPinReserve).</summary>
        private const long HostPinReserve = 4L << 30;

        /// <summary>Host memory a table copy leaves beside itself (the direct engines' rule).</summary>
        private const long HostTableCopyHeadroom = 6L << 30;

        /// <summary>A file-backed table into process memory, then served from there: read from the model file with explicit
        /// parallel reads on threads of their own (<see cref="GgufFile.TryCopyMapped"/>), or, where the table is in no view of
        /// <paramref name="gguf"/> (or a read fails), copied from the mapping in parallel 64 MB pieces. Through the mapping a
        /// table under random-access advice (the PLE table's, given at load) faults 4 KB a page: Flash Next's 28.8 GB table
        /// had not been copied 15 s into a cold run on an A40 VM, and its pool threads left the steps' row reads to queue.
        /// It runs beside the rest of the load and the first requests, so its readers keep to a quarter of the cores together
        /// (<see cref="GgufFile.BackgroundCopyCores"/>): many while storage delivers, a few while they copy from memory.</summary>
        internal static unsafe void CopyTableToProcessMemory(QuantizedWeight table, System.Threading.CancellationToken cancel,
            GgufFile gguf = null)
        {
            long bytes = table.RawBytes;
            IntPtr source = table.Data, copy = QuantizedWeight.AllocateBuffer(bytes);
            try
            {
                bool read;
                try { read = gguf != null && gguf.TryCopyMapped(source, bytes, copy, GgufFile.DefaultWarmThreads(), cancel,
                    GgufFile.BackgroundCopyCores()); }
                catch (IOException) { read = false; }
                if (!read)
                {
                    const long Piece = 64L << 20;
                    long pieces = (bytes + Piece - 1) / Piece, next = -1;
                    GgufFile.RunReaders((int)Math.Clamp(pieces, 1, GgufFile.DefaultWarmThreads()), _ =>
                    {
                        for (long i; (i = System.Threading.Interlocked.Increment(ref next)) < pieces && !cancel.IsCancellationRequested;)
                        {
                            long at = i * Piece, n = Math.Min(Piece, bytes - at);
                            Buffer.MemoryCopy((void*)(source + (nint)at), (void*)(copy + (nint)at), n, n);
                        }
                    });
                    cancel.ThrowIfCancellationRequested();
                }
            }
            catch
            {
                QuantizedWeight.FreeBuffer(copy);
                throw;
            }
            table.AdoptHostCopy(copy);
        }

        /// <summary>The (pointer, bytes) slices of every routed expert the host computes, one per gate/up/down part, the
        /// most-routed first when a routing profile covers the layer.</summary>
        private IEnumerable<(IntPtr Pointer, long Bytes)> HostServedExpertSlices()
        {
            if (_expertOnHost == null) yield break;
            var order = new List<(ulong Count, int Layer, int Expert)>();
            for (int l = 0; l < Config.NumLayers; l++)
            {
                if (!_expertOnHost[l] || HasPinnedExperts(l) || !TryGetLayerExperts(l, out _, out _, out _)) continue;
                var held = new HashSet<int>(_placedTierExperts?[l] ?? Array.Empty<int>());
                ReadOnlySpan<ulong> counts = _routingProfile != null && _routingProfile.CoversLayers(new[] { l }) ? _routingProfile.Counts(l) : default;
                for (int e = 0; e < _numExperts; e++)
                    if (!held.Contains(e)) order.Add((counts.IsEmpty ? 0 : counts[e], l, e));
            }
            order.Sort((a, b) => b.Count.CompareTo(a.Count));
            foreach (var (_, l, e) in order)
            {
                TryGetLayerExperts(l, out var gate, out var up, out var down);
                foreach (StackedExpertWeights w in new[] { gate, up, down })
                    if (w != null) yield return (w.Data + (nint)(e * w.PerExpertRawBytes), w.PerExpertRawBytes);
            }
        }

        /// <summary>Tests: the background warm and page locks done (TS_HOST_WARM_WAIT's wait, without the process setting).</summary>
        internal void WaitHostWarmForTests() => _hostWarm?.Wait();
        internal System.Threading.Tasks.Task HostWarmForTests => _hostWarm;

        private void StopHostWarm()
        {
            if (_hostWarmCancel != null)
            {
                _hostWarmCancel.Cancel();
                try { _hostWarm?.Wait(); }
                catch (AggregateException) { }
                _hostWarmCancel.Dispose();
                _hostWarmCancel = null;
                _hostWarm = null;
            }
            // Unlocked before the mappings go, whether or not a warm ran (the locks a load without one took, or a test's):
            // a registration outliving its mapping stays the driver's pin of the old pages, and the next mapping at those
            // addresses then uploads them in place of its own (a later model computed from another file's weights).
            _hostPins?.Dispose();
            _hostPins = null;
        }

        /// <summary>The page-locked file ranges of the offloaded experts (<see cref="IHostRangePinner"/>), or null.</summary>
        private IDisposable _hostPins;

        /// <summary>
        /// The runs of host-served experts in every offloaded layer's gate, up and down stacks on a tensor executor: the
        /// experts a prompt chunk stages (the tier's members are copied to the device at load). Locking only these keeps
        /// the locked total at the host's share - Flash Next UD-Q2_K_XL on an A40: 9.5 GB, not the 46 GB of whole stacks,
        /// which also outran the pin budget of a 50 GB container and left a third of the layers' copies pageable (each one
        /// then blocked the thread that launches the step). Experts an adaptive trade moves to the host later are locked
        /// by the executor when it first stages them.
        /// </summary>
        private List<(IntPtr Pointer, long Bytes)> HostExpertRuns()
        {
            var runs = new List<(IntPtr, long)>();
            if (IsGgmlBackend) return runs;
            // The plan's layers, or an explicit --cpu-moe's (the plan is then left empty): the locks had covered only the
            // planned ones, so an explicit offload staged every prompt's experts through pageable copies and the device
            // could stage none of a step's misses.
            for (int l = 0; l < Config.NumLayers; l++)
            {
                if (!IsExpertLayerOffloaded(l) || !TryGetLayerExperts(l, out var gate, out var up, out var down)) continue;
                var held = new HashSet<int>(_placedTierExperts?[l] ?? Array.Empty<int>());
                foreach (StackedExpertWeights w in new[] { gate, up, down })
                {
                    if (w == null || w.Data == IntPtr.Zero) continue;
                    for (int e = 0; e < _numExperts;)
                    {
                        if (held.Contains(e)) { e++; continue; }
                        int first = e;
                        while (e < _numExperts && !held.Contains(e)) e++;
                        runs.Add((w.Data + (nint)(first * w.PerExpertRawBytes), (e - first) * w.PerExpertRawBytes));
                    }
                }
            }
            return runs;
        }

        /// <summary>A host-only table is read a few rows a token, on demand: warming every row at load read 28.8 GB
        /// (Flash Next's PLE table) the page cache could not keep.</summary>
        protected override bool ShouldPrefaultWeight(GgufTensorInfo info) => !IsHostOnlyWeight(info.Name);

        /// <summary>Decide <see cref="_expertOnHost"/> before the first forward: on the GGML backends once the weights and
        /// caches exist; on the tensor executors before residency (<see cref="PlanTensorExecutorPlacement"/>).</summary>
        private void PlanExpertPlacement()
        {
            if (!_anyMoe || _mesh.TensorParallel > 1 || LayerSplitGroup != null)
                return;
            if (!IsGgmlBackend)
            {
                PlanTensorExecutorPlacement();
                return;
            }
            int n = Config.NumLayers;
            if (_mesh.Stages > 1)
            {
                // Explicit flags already name the layers; otherwise each stage plans against its own GPU.
                if (!MoeOffload.IsExplicitlySet && (_backend == BackendType.GgmlCuda || DiscreteGgmlVulkan))
                    PlanCudaStages(n);
                return;
            }
            if (MoeOffload.IsExplicitlySet)
            {
                if (!MoeOffload.IsEnabled || _backend == BackendType.GgmlCpu)
                    return;
                // An explicit offload still records routing: a --cpu-moe run is how a complete profile is collected.
                AttachRoutingProfile(Config.Architecture, _numExperts);
                if (_backend == BackendType.GgmlMetal)
                {
                    long resident = 0;
                    for (int l = 0; l < n; l++)
                        if (_moeLayer[l] && !MoeOffload.IsLayerOnCpu(l)) resident += LayerExpertBytes(l);
                    ConfigureHostExpertIo(HostExpertIoBudget(resident));
                }
                return;
            }
            if (_backend == BackendType.GgmlCuda || DiscreteGgmlVulkan)
                PlanCuda(n);
            else if (_backend == BackendType.GgmlMetal)
                PlanMetal(n);
        }

        /// <summary>
        /// Tensor parallelism on discrete devices (ggml_cuda, a discrete ggml_vulkan device; one stage of per-rank graphs that
        /// serve host experts, <see cref="RankedHostExpertsServe"/>) whose memory cannot hold every routed expert: whole trailing
        /// layers keep their experts split over the ranks (a share of each on every device) and the first layers run at a host
        /// seam, once, rank 0 carrying the result into the block's sum. Planned before the weights are sharded, since a host-served
        /// layer's stacks stay whole and its experts take the default layout. Every rank holds the same share of a resident layer,
        /// so the device with the least room beside its other weights (rank 0 also takes a drafter: it runs whole there) sizes
        /// the plan, with <see cref="PlanCuda"/>'s headroom and scratch. Without a plan every expert stayed on the devices:
        /// DeepSeek V4.1 Flash 1214 UD-Q2_K_XL (178 GiB of routed experts) at <c>--tp 4</c> on four 46 GB A40s needed 44.5 GiB
        /// of experts on each, and its load could not succeed. Explicit <c>--n-cpu-moe N</c> / <c>--cpu-moe</c> always win; a
        /// model that fits keeps every expert on the devices.
        /// </summary>
        private void PlanTensorParallelExpertPlacement()
        {
            if (!_anyMoe || _mesh.TensorParallel < 2 || _mesh.Stages != 1 || LayerSplitGroup != null || !_rankGraphs
                || !RankedHostExpertsServe || MoeOffload.IsExplicitlySet || !(_backend == BackendType.GgmlCuda || DiscreteGgmlVulkan))
                return;
            int n = Config.NumLayers, ranks = _mesh.TensorParallel;
            // A resident layer's routed experts on each rank: its share of every expert (the stacks split by rows or by
            // whole quantization blocks of the input, the same bytes on every rank).
            var share = new long[n];
            long allShares = 0;
            for (int l = 0; l < n; l++)
                allShares += share[l] = _moeLayer[l] ? (LayerExpertBytes(l) + ranks - 1) / ranks : 0;
            int resident;
            string detail;
            if (PlanResidentExpertLayersForTests.Value is int forced)
            {
                resident = forced;
                detail = "resident layers forced by a test";
            }
            else
            {
                long[] other = TensorParallelRankWeightBytes();
                int tightest = -1;
                long room = long.MaxValue, tightestFree = 0, tightestPending = 0, tightestHeadroom = 0;
                bool fits = true;
                var report = new List<string>();
                for (int r = 0; r < ranks; r++)
                {
                    if (!TryGetRankDeviceMemory(r, out long free, out long total) || total <= 0)
                        return;   // unknown: the uploads decide (RefuseRankGraphWeightsThatCannotFit)
                    long pending = NotePlanned(r, checked(other[r] + (r == 0 ? _pendingDraftBytes : 0)));
                    long headroom = GpuMemoryBudget.ResolveHeadroomBytes(total);
                    fits &= allShares + pending + headroom <= free;
                    long left = free - pending - headroom - DeviceScratchBytes;
                    report.Add($"rank {r} free {Gb(free)}, other weights {Gb(pending)}");
                    if (left < room)
                        (room, tightest, tightestFree, tightestPending, tightestHeadroom) = (left, r, free, pending, headroom);
                }
                if (fits)
                    return;
                resident = PlanCudaDeviceExpertLayers(share, tightestPending, tightestFree, tightestHeadroom, 0);
                detail = $"tensor parallel over {ranks} devices, each resident layer's experts split over them ({string.Join("; ", report)}); "
                    + $"rank {tightest} sizes the plan, reserved scratch {Gb(DeviceScratchBytes)} each";
            }
            if (resident >= n)
                return;
            _expertOnHost = new bool[n];
            for (int l = 0; l < n - Math.Max(0, resident); l++) _expertOnHost[l] = _moeLayer[l];
            ReportExpertPlacement("planned", detail + "; the host computes each offloaded layer once, rank 0 carrying it; --n-cpu-moe N overrides");
        }

        /// <summary>Device <paramref name="rank"/>'s (free, total) memory (<see cref="DeviceMemoryForTests"/> in tests).</summary>
        private static bool TryGetRankDeviceMemory(int rank, out long free, out long total)
        {
            if (DeviceMemoryForTests.Value is { } given)
            {
                (free, total) = given(rank);
                return true;
            }
            GgmlBasicOps.SetActiveRank(rank);
            try { return GgmlBasicOps.TryGetDeviceMemoryInfo(out free, out total); }
            finally { GgmlBasicOps.SetActiveRank(0); }
        }

        /// <summary>
        /// What each rank of a one-stage tensor-parallel placement will hold besides the trunk's routed experts, before the
        /// weights are sharded (<see cref="PrepareRankGraphResidency"/>'s placement): a sharded projection's share, a whole weight
        /// on every rank that reads it, the head's vocabulary slices (and the whole head on rank 0 beside a drafter), the embedding
        /// on rank 0, the float weights on every rank. Host-only tables are not counted.
        /// </summary>
        private long[] TensorParallelRankWeightBytes()
        {
            int ranks = _mesh.TensorParallel;
            var bytes = new long[ranks];
            var sharded = new HashSet<string>(StringComparer.Ordinal);
            foreach (WeightShardSpec spec in DescribeStageWeights(0))
                if (spec.Storage is WeightStorage.Matrix or WeightStorage.Vector) sharded.Add(spec.Name);
            bool drafter = DraftLayerCount > 0 || _pendingDraftBytes > 0;
            foreach (var (name, q) in _quantWeights)
            {
                if (IsExpertMember(name) || MoeCpuOffloadConfig.IsRoutedExpertWeightName(name) || IsHostOnlyWeight(name)) continue;
                if (name == "token_embd.weight")
                {
                    bytes[0] += q.RawBytes;
                    continue;
                }
                if (sharded.Contains(name) || name == "output.weight")
                {
                    for (int r = 0; r < ranks; r++) bytes[r] += (q.RawBytes + ranks - 1) / ranks;
                    if (name == "output.weight" && drafter) bytes[0] += q.RawBytes;
                    continue;
                }
                int reader = RankReadingWeight(name);
                for (int r = 0; r < ranks; r++)
                    if (reader < 0 || r == reader) bytes[r] += q.RawBytes;
            }
            foreach (var (name, t) in _weights)
            {
                if (IsHostOnlyWeight(name)) continue;
                long b = t.Storage.ByteLength;
                for (int r = 0; r < ranks; r++) bytes[r] += sharded.Contains(name) ? (b + ranks - 1) / ranks : b;
            }
            bytes[0] += DraftLayerExpertBytes();   // the drafter runs whole there
            return bytes;
        }

        /// <summary>A discrete ggml_vulkan device: planned as discrete ggml_cuda VRAM is (<see cref="PlanCuda"/>). Without a plan it
        /// kept every routed expert resident, so a model past its VRAM failed to load (DeepSeek V4.1 GSQ-RCO IQ2_XXS on an A40: the
        /// first 0.9 GiB expert stack found no device memory) unless <c>--n-cpu-moe</c> named the layers, and no tier was made.</summary>
        private bool DiscreteGgmlVulkan => _backend == BackendType.GgmlVulkan && !GgmlBasicOps.IsActiveDeviceIntegrated();

        /// <summary>Discrete VRAM (ggml_cuda, a discrete ggml_vulkan device): whole trailing layers within the free memory, or a
        /// tier of the same bytes.</summary>
        private void PlanCuda(int n)
        {
            var layerBytes = new long[n];
            long allExperts = 0;
            for (int l = 0; l < n; l++)
                allExperts += layerBytes[l] = _moeLayer[l] ? LayerExpertBytes(l) : 0;
            int resident;
            long free = 0, total = 0, pending = 0;
            bool forcedResident = PlanResidentExpertLayersForTests.Value is int;
            if (PlanResidentExpertLayersForTests.Value is int forced)
                resident = forced;
            else
            {
                if (!GgmlBasicOps.TryGetDeviceMemoryInfo(out free, out total) || total <= 0)
                    return;
                // The caches and float weights were filled on the host; their first device bindings are still to come, and the
                // file-backed weights go up with the routed experts after this plan.
                pending = NotePlanned(0, checked(CacheBytes() + _pendingDraftBytes + DraftLayerExpertBytes() + DeviceBoundFloatBytes()
                    + DeferredWeightFileBytes(GgmlBasicOps.GetActiveRank())));
                long headroom = GpuMemoryBudget.ResolveHeadroomBytes(total);
                // Experts that fit beside everything else stay whole on the device: the plan's scratch reserve is Flash Next's
                // prompt arena, and on a 24 GB slice it offloaded 5 of Qwen3.6-35B-A3B's 40 layers that run whole there
                // (decode 73.6 against 85.9 tok/s on an RTX PRO 6000 MIG slice).
                if (allExperts + pending + headroom <= free)
                    return;
                resident = PlanCudaDeviceExpertLayers(layerBytes, pending, free, headroom, 0);
            }
            if (resident >= n)
                return;
            long vram = 0;
            for (int l = n - resident; l < n; l++) vram += layerBytes[l];
            // A tier keeps experts, not whole layers: what the last whole layer left free holds more of them (TierRoom).
            if (!forcedResident && _backend == BackendType.GgmlCuda)
                vram = TierRoom(allExperts, pending, free, GpuMemoryBudget.ResolveHeadroomBytes(total), TierScratchBytes(0));
            // A tier of the resident layers' bytes, on a discrete ggml_vulkan device as on ggml_cuda, whatever the host's page cache
            // holds. A tier leaves the host the long tail of every layer's routes, which a host that cannot cache its experts
            // reads from disk, so from 9e420d1d to 6498b856 that host took whole layers on Vulkan; once the tier's adaptive swaps
            // took only resident experts and copied them on the device's copy engine (6498b856), the tier won there too: DeepSeek
            // V4.1 GSQ-RCO IQ2_XXS on an A40 in a 55 GB cgroup (100 GB of host experts either way), ABBA x3, tiered against
            // whole layers: decode 5.85 against 4.05 tok/s median (five tiered passes of six above every whole-layer pass),
            // text_short TTFT 22.9 against 27.1 s, an 8K prompt 76.6 against 102.0 s, four 8K prompts at once 165-170 against
            // 225 s (8.2-8.5 against 6.0-6.2 tok/s aggregate, 4 of 4 served).
            if (TryPlanExpertTiers(vram, long.MaxValue, unified: false))
                return;
            // Whole layers (tiers off, or no routing profile yet: this load records one) on a discrete ggml_vulkan device keep
            // beside their experts what a serving step holds, not the tier plan's fixed graph scratch and 1/16 headroom
            // (WholeLayerReserveBytes).
            string why = null;
            if (DiscreteGgmlVulkan && !forcedResident)
            {
                long reserve = WholeLayerReserveBytes(total);
                resident = PlanCudaDeviceExpertLayers(layerBytes, pending, free, reserve, 0, scratchBytes: 0);
                why = $"{Math.Min(resident, n)} layers stay on the device beside {Gb(pending)} of other weights and caches and a "
                    + $"{Gb(reserve)} reserve";
                if (resident >= n)
                    return;
            }
            _expertOnHost = new bool[n];
            for (int l = 0; l < n - resident; l++) _expertOnHost[l] = _moeLayer[l];
            ReportExpertPlacement("planned", $"{(_backend == BackendType.GgmlVulkan ? "Vulkan" : "CUDA")} free {Gb(free)}"
                + (why == null ? $", reserved scratch {Gb(DeviceScratchBytes)}" : "; " + why) + "; --n-cpu-moe N overrides");
        }

        /// <summary>
        /// Whole host layers (no tiers) whose routed experts the host's page cache cannot hold - an explicit <c>--n-cpu-moe</c>,
        /// or the automatic plan's whole layers where it takes no tier - on a discrete ggml_vulkan device: their prompt-width
        /// spans stream each routed expert to the device once through the prompt conveyor, read with many preads in flight
        /// (GgmlBasicOps.MoeWholeLayerPromptStacks). DeepSeek V4.1 GSQ-RCO IQ2_XXS on an A40 in a 55 GB cgroup, 31 whole host
        /// layers (100.2 GB of experts), ABBA x3: an 8K prompt 220 -> 104 s, a 1,948-token one 59.3 -> 27.4 s. Where the cache
        /// holds them the stream path's uploads from cached pages are faster (Qwen3.8 Flash Next --n-cpu-moe 18, 16 GiB: an 8K
        /// prompt 13.4 s against 20.2 with the conveyor), so those layers keep it.
        /// </summary>
        private void MarkWholeLayerPromptConveyor()
        {
            if (!DiscreteGgmlVulkan || _placedTierExperts != null || _mesh.Stages > 1
                || _mesh.TensorParallel > 1)
                return;
            var gates = new List<IntPtr>();
            long bytes = 0;
            for (int l = 0; l < Config.NumLayers; l++)
                if (_moeLayer[l] && IsExpertLayerOffloaded(l) && TryGetLayerExperts(l, out var gate, out _, out _) && gate.Data != IntPtr.Zero)
                {
                    gates.Add(gate.Data);
                    bytes += LayerExpertBytes(l);
                }
            if (gates.Count == 0 || ExpertPlacementPlanner.HostCacheHoldsExperts(bytes,
                    HostMemoryAvailableForTests.Value ?? MappedTableWarm.HostMemoryAvailable(), out long room))
                return;
            GgmlBasicOps.MoeWholeLayerPromptStacks(gates.ToArray(), on: true);
            Console.WriteLine($"[moe-offload] {Config.Architecture}: {gates.Count} whole host layers' prompt spans stream their experts to the "
                + $"device through the prompt conveyor ({Gb(bytes)} of experts, past the {Gb(room)} the host's page cache can hold).");
        }

        /// <summary>
        /// What a whole-layer plan keeps free on a discrete ggml_vulkan device beside its resident experts, the other weights and
        /// the caches as allocated: the runtime's own headroom beside its slots (<see cref="DeviceHeadroom"/>), the prompt
        /// conveyor's device staging and one step's compute - the tier plan's fixed 3 GiB of graph scratch and 1/16 of the card
        /// kept DeepSeek V4.1 GSQ-RCO IQ2_XXS to 9 device layers on an A40 where --n-cpu-moe 30 keeps 10 and decoded 3.95
        /// against 3.50 tok/s. With 10 layers (32.5 GiB of experts, 37.9 GiB of weights) four 8K prompts at once peaked at
        /// 42.9 GiB of the card's 45.0 and one 32K prompt at 41.4, every request served, none refused.
        /// </summary>
        internal static long WholeLayerReserveBytes(long totalBytes)
            => DeviceHeadroom(totalBytes) + WholeLayerConveyorStagingBytes + WholeLayerStepComputeBytes;

        /// <summary>The prompt conveyor's device staging: a group's stacks (512 MiB, kGroupedStagingBytes) and the routes' rows.</summary>
        private const long WholeLayerConveyorStagingBytes = 640L << 20;

        /// <summary>One step's compute buffers beside the caches.</summary>
        private const long WholeLayerStepComputeBytes = 1L << 30;

        /// <summary>Tests: the host's available memory in bytes (<see cref="MappedTableWarm.HostMemoryAvailable"/>'s reading) for
        /// the plans this flow makes.</summary>
        internal static readonly System.Threading.AsyncLocal<long?> HostMemoryAvailableForTests = new();

        /// <summary>Tests: what the plan of the discrete GGML devices counted on each rank or stage besides the trunk's routed experts.</summary>
        internal long[] PlannedOtherBytesForTests { get; private set; }

        private long NotePlanned(int device, long bytes)
            => (PlannedOtherBytesForTests ??= new long[Math.Max(_mesh.TensorParallel, _mesh.Stages)])[device] = bytes;

        /// <summary>Tests: the trailing MoE layers whose experts the device holds, in place of the plan's sizing to the device's
        /// free memory (<see cref="PlanCuda"/>).</summary>
        internal static readonly System.Threading.AsyncLocal<int?> PlanResidentExpertLayersForTests = new();

        /// <summary>Tests: the device bytes the load-time locking of the tiered stacks reserves for the runtime's own allocations
        /// (default <see cref="ExpertPlacementPlanner.DeviceScratchBytes"/>).</summary>
        internal static readonly System.Threading.AsyncLocal<long?> TierStreamLockReserveForTests = new();

        /// <summary>Tests: whether each layer's routed experts run on the host (null: no plan offloaded any).</summary>
        internal bool[] ExpertOnHostForTests => _expertOnHost;

        private protected override void EnterStageOfLayer(int layer)
        {
            if (_mesh is { Stages: > 1 }) EnterStage(_mesh.StageOf(layer));
        }

        /// <summary>Tests: the experts the plan gave <paramref name="layer"/>'s device tier (null: no tier planned).</summary>
        internal int[] PlannedTierForTests(int layer) => _placedTierExperts?[layer];

        /// <summary>
        /// A tensor executor on one discrete device (direct CUDA), planned before residency, whose preload uploads every
        /// expert member it is not told to leave on the host: the trailing MoE layers whose experts fit beside every other
        /// weight (none resident yet), the slot reserve and the headroom stay on the device; the first layers run their
        /// experts through the model's expert host (<see cref="GraphOp.MoeHostExperts"/>), with each layer's most-routed
        /// experts in a device tier where a routing profile ranks them. Unified memory (MLX) keeps every expert where the
        /// mapping is. Explicit <c>--n-cpu-moe N</c> / <c>--cpu-moe</c> win.
        /// </summary>
        private void PlanTensorExecutorPlacement()
        {
            if (_allocator is not IDeviceMemoryInfo memory || memory.SharesHostMemory)
                return;
            if (_mesh.Stages > 1)
            {
                PlanTensorExecutorStages();
                return;
            }
            LeaveSlotRoomBesideExpertStaging(_allocator);
            int n = Config.NumLayers;
            if (MoeOffload.IsExplicitlySet)
            {
                if (MoeOffload.IsEnabled)
                    AttachRoutingProfile(Config.Architecture, _numExperts);
                return;
            }
            if (!memory.TryGetDeviceMemory(out long free, out long total))
                return;
            var layerBytes = new long[n];
            long allExperts = 0;
            for (int l = 0; l < n; l++)
                allExperts += layerBytes[l] = _moeLayer[l] ? LayerExpertBytes(l) : 0;
            // Nothing is resident yet: every other weight, the draft, the first slot (its states and initial caches) are to come.
            long pending = checked(AcceleratorBoundNonExpertBytes() + _pendingDraftBytes + TensorExecutorSlotReserveBytes
                + SpeculationReserveBytes);
            long headroom = GpuMemoryBudget.ResolveHeadroomBytes(total);
            int? forced = PlanResidentExpertLayersForTests.Value;
            if (forced == null && allExperts + pending + headroom + DeviceScratchBytes <= free)
                return;
            // Offloading into tiers (the tensor executors): the direct engines' budget, a GiB beside the
            // caches, the non-expert weights, the prompt scratch and the staging reserve (below). The general headroom (1/16 of the card)
            // and a layer's staging held Qwen3.8 Flash Next UD-Q2_K_XL's tier at 34.4 GB on an A40, where the engine kept
            // 38.5 GB: 37 GB held 99.92% of the profiled routes, decoded 60.3 / 56.5 tok/s (short / after 4K) against 56.3 /
            // 54.6, and still prefilled a 16K prompt in 8.6 s.
            long largest = 0;
            for (int l = 0; l < n; l++) largest = Math.Max(largest, layerBytes[l]);
            bool tiers = ExpertTiersEnabled();
            if (tiers) headroom = 1L << 30;
            // The staging arena a prompt chunk's host experts go through is allocated at the load's warm-up beside the tier as
            // beside resident layers: left out of a tier's budget, DeepSeek V4.1 GSQ-RCO IQ2_XXS on an A40 (38.2 GB of tiered
            // experts, a 1.6 GB arena) left 0.31 GB past the headroom and a prompt step, and every request past the first was
            // refused its slot (C=1 8K prompts, C=4 short ones).
            pending += Math.Min(largest, StagingReserveCapBytes);
            int resident = forced ?? PlanCudaDeviceExpertLayers(layerBytes, pending, free, headroom, 0);
            if (resident >= n)
                return;
            long deviceExpertBytes = 0;
            for (int l = n - resident; l < n; l++) deviceExpertBytes += layerBytes[l];
            if (TryPlanTensorExecutorTiers(new[] { (0, n, deviceExpertBytes) }))
                return;
            _expertOnHost = new bool[n];
            for (int l = 0; l < n - resident; l++) _expertOnHost[l] = _moeLayer[l];
            ReportExpertPlacement("planned", $"device free {Gb(free)}; --n-cpu-moe N overrides");
        }

        /// <summary>
        /// <see cref="PlanTensorExecutorPlacement"/> for a whole-layer split on direct CUDA: each stage plans its own layers against
        /// its own device, with the one-device plan's reserves. A stage whose experts all fit keeps them resident; the others run
        /// theirs through the expert host, with a tier of the most-routed ones on the stage's device. Before, a layer split of
        /// direct CUDA had no plan and refused any model whose experts do not fit the devices together: DeepSeek V4.1 1214 GSQ-RCO
        /// IQ2_XXS over two 46 GB A40s (132 GB of routed experts).
        /// </summary>
        private void PlanTensorExecutorStages()
        {
            if (_backend != BackendType.Cuda || _rankGraphs || _mesh.TensorParallel > 1 || LayerSplitGroup != null)
                return;
            for (int s = 0; s < _mesh.Stages; s++) LeaveSlotRoomBesideExpertStaging(_mesh.Allocator(s, 0));
            if (MoeOffload.IsExplicitlySet)
            {
                if (MoeOffload.IsEnabled)
                    AttachRoutingProfile(Config.Architecture, _numExperts);
                return;
            }
            int n = Config.NumLayers;
            bool tiers = ExpertTiersEnabled();
            long[] other = StageNonExpertBytes();
            var plans = new List<(int From, int To, long Budget)>();
            int? forced = PlanResidentExpertLayersForTests.Value;   // of each stage
            var onHost = new bool[n];
            var details = new List<string>();
            for (int s = 0; s < _mesh.Stages; s++)
            {
                if (_mesh.Allocator(s, 0) is not IDeviceMemoryInfo device || !device.TryGetDeviceMemory(out long free, out long total) || total <= 0)
                    return;   // unknown: the uploads decide
                (int from, int to) = StageLayers(s);
                var layerBytes = new long[to - from];
                long stageExperts = 0, largest = 0;
                for (int l = from; l < to; l++)
                {
                    stageExperts += layerBytes[l - from] = _moeLayer[l] ? LayerExpertBytes(l) : 0;
                    largest = Math.Max(largest, layerBytes[l - from]);
                }
                // As one device's plan: nothing is resident yet, and the draft goes to the head's stage.
                long pending = checked(other[s] + (s == _mesh.Stages - 1 ? _pendingDraftBytes + SpeculationReserveBytes : 0)
                    + TensorExecutorSlotReserveBytes);
                long headroom = GpuMemoryBudget.ResolveHeadroomBytes(total);
                if (forced == null && stageExperts + pending + headroom + DeviceScratchBytes <= free)
                    continue;
                if (tiers) headroom = 1L << 30;
                pending += Math.Min(largest, StagingReserveCapBytes);
                int resident = forced is int count ? Math.Min(count, to - from) : PlanCudaDeviceExpertLayers(layerBytes, pending, free, headroom, 0);
                if (resident >= to - from)
                    continue;
                long budget = 0;
                for (int l = to - resident; l < to; l++) budget += layerBytes[l - from];
                for (int l = from; l < to - resident; l++) onHost[l] = _moeLayer[l];
                plans.Add((from, to, budget));
                details.Add($"stage {s}: {to - from - resident} of {to - from} layers on the host, device free {Gb(free)}");
            }
            if (plans.Count == 0 || TryPlanTensorExecutorTiers(plans))
                return;
            _expertOnHost = onHost;
            ReportExpertPlacement("planned per stage", $"{string.Join("; ", details)}; --n-cpu-moe N overrides");
        }

        /// <summary><see cref="AcceleratorBoundNonExpertBytes"/> by the whole-layer stage whose device holds each weight.</summary>
        private long[] StageNonExpertBytes()
        {
            var bytes = new long[_mesh.Stages];
            foreach (var (name, q) in _quantWeights)
                if (!_stackedExpertMemberNames.Contains(name) && !MoeCpuOffloadConfig.IsRoutedExpertWeightName(name) && !IsHostOnlyWeight(name))
                    bytes[StageOfWeight(name)] += q.RawBytes;
            foreach (var (name, t) in _weights)
                if (!IsHostOnlyWeight(name)) bytes[StageOfWeight(name)] += t.Storage.ByteLength;
            bytes[^1] += DraftLayerExpertBytes();
            return bytes;
        }

        /// <summary>A slot's states and its first caches, reserved when a tensor executor plans before any slot exists.</summary>
        private const long TensorExecutorSlotReserveBytes = 1L << 30;

        /// <summary>
        /// The direct CUDA executor's staging arenas for host experts (sized at the load's warm-up from the free memory) leave the
        /// room a request's slot is admitted with: the headroom, the narrowest prompt step and the slot reserve the plan made
        /// (<see cref="TensorExecutorSlotReserveBytes"/>). Beside the executor's own 1 GiB, DeepSeek V4.1 on an A40 (34.9 GB of
        /// tiered experts) kept a 2 GiB arena and then refused every 8K-token prompt's slot (0.17 GB past the headroom and a
        /// prompt step).
        /// </summary>
        private void LeaveSlotRoomBesideExpertStaging(IAllocator device)
        {
            if (_backend != BackendType.Cuda || ExecutorFor(device) is not TensorSharp.Cuda.CudaGraphExecutor cuda
                || device is not IDeviceMemoryInfo memory || !memory.TryGetDeviceMemory(out _, out long total) || total <= 0)
                return;
            cuda.StagingFreeFloorBytes = CudaStagingFloorBytes(total);
        }

        /// <summary>The free memory the direct CUDA executor's staging arenas leave on a device of <paramref name="total"/> bytes
        /// (<see cref="LeaveSlotRoomBesideExpertStaging"/>); never under the executor's own 1 GiB.</summary>
        internal long CudaStagingFloorBytes(long total)
            => Math.Max(1L << 30, DeviceHeadroom(total) + NarrowestPromptStepBytes + TensorExecutorSlotReserveBytes);

        /// <summary>Device memory a speculating request holds beside its slot (a family whose verify windows keep a state after
        /// each row): an offloaded plan leaves it free.</summary>
        protected virtual long SpeculationReserveBytes => 0;

        /// <summary>Most device memory an offloaded plan leaves for staging a prompt chunk's experts (one layer's worth).</summary>
        private const long StagingReserveCapBytes = 2L << 30;

        /// <summary>
        /// Every MoE layer of <paramref name="plans"/>' layers [From, To) through the expert host, each layer keeping its most-routed
        /// experts in a device tier of the plan's Budget bytes in all (one plan a device: the model's, or each stage's of a layer
        /// split; the layers of no plan keep every expert on their device): ranked by the routing profile where it has a layer's routes, an equal
        /// share of the layer's experts where it has not (as the Qwen3.8 engines planned without one; this load records the
        /// routing for the next). False when tiers are switched off.
        /// </summary>
        private bool TryPlanTensorExecutorTiers(IReadOnlyList<(int From, int To, long Budget)> plans)
        {
            if (!ExpertTiersEnabled())
                return false;
            AttachRoutingProfile(Config.Architecture, _numExperts);
            int n = Config.NumLayers;
            var moeLayers = new List<int>(n);
            var expertBytes = new long[n];
            for (int l = 0; l < n; l++)
            {
                if (!_moeLayer[l] || !plans.Any(p => l >= p.From && l < p.To) || !TryGetLayerExperts(l, out var gate, out var up, out var down))
                    continue;
                moeLayers.Add(l);
                expertBytes[l] = gate.PerExpertRawBytes + up.PerExpertRawBytes + down.PerExpertRawBytes;
            }
            if (moeLayers.Count == 0)
                return false;
            // The plan's counts: the profile's for the layers it covers, one route per expert for the others (an equal
            // share, the lower ids first).
            var plan = new MoeRoutingProfile(_routingProfile?.Identity ?? "plan", n, _numExperts);
            var uniform = new ulong[_numExperts];
            Array.Fill(uniform, 1UL);
            int ranked = 0;
            foreach (int l in moeLayers)
            {
                if (_routingProfile != null && _routingProfile.CoversLayers(new[] { l }))
                {
                    plan.Add(l, _routingProfile.Counts(l));
                    ranked++;
                }
                else plan.Add(l, uniform);
            }
            long? requested = ExpertTierBudgetOverride(Environment.GetEnvironmentVariable("TS_MOE_HOT_TIER_GB"));
            // The override is the whole model's: each device's tier takes its share of it.
            var tiers = new int[n][];
            long budget = 0;
            foreach (var (from, to, own) in plans)
            {
                long bytes = requested is long whole ? whole / plans.Count : own;
                budget += bytes;
                var ownExpertBytes = new long[n];
                for (int l = from; l < to; l++) ownExpertBytes[l] = expertBytes[l];
                int[][] selected = plan.SelectTiers(ownExpertBytes, bytes);
                for (int l = from; l < to; l++) tiers[l] = selected[l];
            }
            // The tier still trades where it holds (nearly) every profiled route, as the direct engines did: a profile counts the
            // routes of the text it was recorded on, and other text routes elsewhere. Qwen3.8 Flash Next UD-Q2_K_XL on an A40
            // (37.3 GB of experts, 99.93% of the profiled routes), four web-UI conversations one after another: held, 6,097
            // routes ran on the host and each request decoded 49.1 tok/s; trading, 765 routes (2,410 trades) and 59.8 tok/s
            // (the engine 62.6); four at once 22.3 against 27.8.
            _tierRouteCoverage = ranked == moeLayers.Count ? TierRouteCoverage(moeLayers, tiers) : 0;
            _expertOnHost = new bool[n];
            foreach (int l in moeLayers) _expertOnHost[l] = true;
            _placedTierExperts = new int[n][];
            long held = 0;
            for (int l = 0; l < n; l++)
            {
                _placedTierExperts[l] = tiers[l] ?? Array.Empty<int>();
                held += _placedTierExperts[l].Length * expertBytes[l];
            }
            Console.WriteLine($"[moe-offload] {Config.Architecture} (tiered): every MoE layer's routed experts run through the " +
                (plans.Count == 1 ? "expert host; the device keeps" : $"expert host; the {plans.Count} stages' devices keep") +
                $" each layer's most-routed experts ({Gb(held)} of {Gb(budget)}), " +
                (ranked == moeLayers.Count ? $"ranked by {_routingProfilePath}{(_tierRouteCoverage > 0 ? $"; {_tierRouteCoverage * 100:F2}% of the profiled routes" : "")}."
                    : ranked > 0 ? $"{ranked} of {moeLayers.Count} layers ranked by {_routingProfilePath}, the others an equal share."
                    : "an equal share of each layer (no routing profile yet: this load records one)."));
            return true;
        }

        /// <summary>The share of the profiled routes the planned tier holds (0 without a profile for every layer).</summary>
        private double _tierRouteCoverage;

        private double TierRouteCoverage(List<int> layers, int[][] tiers)
        {
            double held = 0, all = 0;
            foreach (int l in layers)
            {
                ReadOnlySpan<ulong> counts = _routingProfile.Counts(l);
                var tier = new HashSet<int>(tiers[l] ?? Array.Empty<int>());
                for (int e = 0; e < counts.Length; e++)
                {
                    all += counts[e];
                    if (tier.Contains(e)) held += counts[e];
                }
            }
            return all > 0 ? held / all : 0;
        }

        /// <summary>Whether a tensor executor uploads expert <paramref name="expert"/> of <paramref name="layer"/> at
        /// residency: a resident layer's experts, and an offloaded layer's tier.</summary>
        private bool PreloadsExpert(int layer, int expert)
            => !IsExpertLayerOffloaded(layer) || (_placedTierExperts?[layer] is { } tier && Array.IndexOf(tier, expert) >= 0);

        /// <summary>
        /// A layer split on discrete GPUs: each stage keeps the experts of its trailing layers that fit its own device's
        /// free memory beside its share of the caches and float weights, and its first layers run at a host seam (the stage
        /// graphs pause there as one device's does). Without it every expert stayed on the devices: Qwen3.8-Flash-Next
        /// UD-Q2_K_XL (75 GB) over 2x A40 asked stage 0's graph for a 21 GB compute buffer and could not load.
        /// </summary>
        private void PlanCudaStages(int n)
        {
            var onHost = new bool[n];
            var details = new List<string>();
            // Per stage: the bytes of the experts a tier on its device may hold, or -1 where it holds them all.
            var residentBytes = new long[_mesh.Stages];
            Array.Fill(residentBytes, -1L);
            long floatBytes = DeviceBoundFloatBytes();
            int? forced = PlanResidentExpertLayersForTests.Value;   // of each stage
            try
            {
                for (int s = 0; s < _mesh.Stages; s++)
                {
                    EnterStage(s);
                    if (!GgmlBasicOps.TryGetDeviceMemoryInfo(out long free, out long total) || total <= 0)
                        return;
                    (int from, int to) = StageLayers(s);
                    var layerBytes = new long[to - from];
                    long stageExperts = 0;
                    for (int l = from; l < to; l++)
                        stageExperts += layerBytes[l - from] = _moeLayer[l] ? LayerExpertBytes(l) : 0;
                    // The stage's share of what binds on first use: its layers' caches, the float weights, the drafter on the
                    // last; and its device's file-backed weights, which go up with the routed experts after this plan.
                    long pending = NotePlanned(s, checked(CacheBytes() * (to - from) / Math.Max(1, n) + floatBytes / _mesh.Stages
                        + (s == _mesh.Stages - 1 ? _pendingDraftBytes + DraftLayerExpertBytes() : 0) + DeferredWeightFileBytes(GgmlBasicOps.GetActiveRank())));
                    long headroom = GpuMemoryBudget.ResolveHeadroomBytes(total);
                    if (forced == null && stageExperts + pending + headroom <= free)
                        continue;
                    int resident = forced is int count ? Math.Min(count, to - from) : PlanCudaDeviceExpertLayers(layerBytes, pending, free, headroom, 0);
                    for (int l = from; l < to - resident; l++) onHost[l] = _moeLayer[l];
                    residentBytes[s] = 0;
                    for (int l = Math.Max(from, to - resident); l < to; l++) residentBytes[s] += layerBytes[l - from];
                    if (forced == null)
                        residentBytes[s] = TierRoom(stageExperts, pending, free, headroom, TierScratchBytes(from));
                    details.Add($"stage {s}: {to - from - resident} of {to - from} layers on the host, device free {Gb(free)}");
                }
            }
            finally
            {
                EnterStage(0);
            }
            if (details.Count == 0)
                return;
            if (TryPlanStagedExpertTiers(residentBytes))
                return;
            _expertOnHost = onHost;
            ReportExpertPlacement("planned per stage", $"{string.Join("; ", details)}; reserved scratch {Gb(DeviceScratchBytes)} each; --n-cpu-moe N overrides");
        }

        /// <summary>The graph scratch a device keeps beside its expert tier, whose layers start at <paramref name="from"/>: by the
        /// widest prompt step that reaches them.</summary>
        private long TierScratchBytes(int from)
            => RowReplay is { Active: true } replay && from >= replay.Layer ? ReplayStageScratchBytes
                : _backend == BackendType.GgmlCuda && _maxSequenceStepRows == StreamedExpertsRingStepRows ? StreamedStageScratchBytes : DeviceScratchBytes;

        /// <summary>
        /// The expert tiers of a layer split: every stage whose experts do not fit its device runs each of its MoE layers at a host
        /// seam and keeps their most-routed experts in a tier on that device, of the bytes the device has for them
        /// (<paramref name="residentBytes"/>, -1 for a stage that holds every expert); the other stages keep theirs resident. False
        /// keeps the whole-layer plan: tiers off, or no profile that covers the model yet - this load then records the routing of
        /// every layer, the resident ones too, as one device's plan does (<see cref="TryPlanExpertTiers"/>). Before, a layer split
        /// never took a tier and recorded nothing: DeepSeek V4.1 1214 GSQ-RCO IQ2_XXS over two A40s computed all routes of 18 of
        /// its 40 layers on the host in every load.
        /// </summary>
        private bool TryPlanStagedExpertTiers(long[] residentBytes)
        {
            if (!ExpertTiersEnabled())
                return false;
            AttachRoutingProfile(Config.Architecture, _numExperts);
            if (_routingProfile == null)
                return false;
            int n = Config.NumLayers;
            var moeLayers = new List<int>(n);
            var expertBytes = new long[n];
            for (int l = 0; l < n; l++)
            {
                if (!_moeLayer[l] || !TryGetLayerExperts(l, out var gate, out var up, out var down))
                    continue;
                moeLayers.Add(l);
                expertBytes[l] = gate.PerExpertRawBytes + up.PerExpertRawBytes + down.PerExpertRawBytes;
            }
            if (moeLayers.Count == 0)
                return false;
            bool profiled = _routingProfile.CoversLayers(moeLayers);
            var plans = new (List<int> Layers, long Fixed, long PerLayerWindow, long Room)[_mesh.Stages];
            // TS_MOE_HOT_TIER_GB is the whole model's: each tiered stage takes its share of it.
            long? requested = ExpertTierBudgetOverride(Environment.GetEnvironmentVariable("TS_MOE_HOT_TIER_GB"));
            int tieredStages = residentBytes.Count(b => b >= 0);
            long hostRoom = PinnedExpertRoom();
            bool windows = true;
            List<int> LayersOf(int s)
            {
                (int from, int to) = StageLayers(s);
                return moeLayers.Where(l => l >= from && l < to).ToList();
            }
            long BudgetOf(int s) => requested is long whole ? whole / tieredStages : residentBytes[s];
            // The stages share the host's memory by what their devices leave it.
            double Left(int s) => residentBytes[s] < 0 ? 0 : Math.Max(0.0, LayersOf(s).Sum(l => expertBytes[l] * (double)_numExperts) - BudgetOf(s));
            double left = Math.Max(1, Enumerable.Range(0, _mesh.Stages).Sum(Left));
            for (int s = 0; s < _mesh.Stages; s++)
            {
                if (residentBytes[s] < 0) continue;
                List<int> layers = LayersOf(s);
                long room = (long)(hostRoom * (Left(s) / left));
                (long fixedBytes, long perLayer) = SplitPinnedWindow(BudgetOf(s), layers, expertBytes, room);
                plans[s] = (layers, fixedBytes, perLayer, room);
                windows &= layers.Count == 0 || perLayer > 0;
            }
            // Without a profile only a window that learns the workload makes a tier worth its host seams.
            if (!profiled && !windows)
            {
                RecordRoutingForALaterTier();
                return false;
            }
            var tiers = new int[n][];
            _expertOnHost = new bool[n];
            _placedTierExperts = tiers;
            try
            {
                for (int s = 0; s < _mesh.Stages; s++)
                {
                    if (residentBytes[s] < 0) continue;
                    (List<int> layers, long budget, long perLayerWindow, long room) = plans[s];
                    var stageExpertBytes = new long[n];
                    foreach (int l in layers) stageExpertBytes[l] = expertBytes[l];
                    int[][] selected = profiled ? _routingProfile.SelectTiers(stageExpertBytes, budget) : UnrankedTiers(layers, expertBytes, budget);
                    foreach (int l in layers)
                    {
                        _expertOnHost[l] = true;
                        tiers[l] = selected[l] ?? Array.Empty<int>();
                    }
                    EnterStage(s);
                    RegisterExpertTiers($"{Config.Architecture} stage {s}", layers, expertBytes, _numExperts, tiers, perLayerWindow, profiled, budget, room);
                }
            }
            finally
            {
                EnterStage(0);
            }
            return true;
        }

        /// <summary>What the host can give page-locked expert copies (0: unknown, or not on this backend):
        /// <c>TS_HOST_MOE_IO_CACHE_GB</c>, or the available memory less a reserve.</summary>
        private long PinnedExpertRoom()
        {
            if (_backend != BackendType.GgmlCuda) return 0;
            if (HostExpertIoBudgetOverride(Environment.GetEnvironmentVariable("TS_HOST_MOE_IO_CACHE_GB")) is long requested)
                return requested;
            long available = HostMemoryAvailableForTests.Value ?? MappedTableWarm.HostMemoryAvailable();
            return Math.Max(0, available - PinnedExpertReserve(available));
        }

        /// <summary><see cref="ModelBase.SplitPinnedWindow(long, int, long, long, int, double, long, bool)"/> for a tier of
        /// <paramref name="budget"/> bytes over <paramref name="layers"/>, whose copies get <paramref name="hostRoom"/>.</summary>
        private (long Fixed, long PerLayerWindow) SplitPinnedWindow(long budget, List<int> layers, long[] expertBytes, long hostRoom)
        {
            if (hostRoom <= 0 || layers.Count == 0) return (budget, 0);
            long all = 0, largest = 0;
            foreach (int l in layers)
            {
                all += expertBytes[l] * _numExperts;
                largest = Math.Max(largest, expertBytes[l]);
            }
            return SplitPinnedWindow(budget, layers.Count, all, largest, _expertsUsed,
                WindowShare(Environment.GetEnvironmentVariable("TS_MOE_WINDOW_SHARE")), hostRoom, PinnedWindowReadsFiles);
        }

        /// <summary>Fixed slots without a profile: the same share of every layer, its first experts; the window's exchange
        /// replaces them by what the workload routes.</summary>
        private int[][] UnrankedTiers(List<int> layers, long[] expertBytes, long budget)
        {
            var tiers = new int[Config.NumLayers][];
            foreach (int l in layers)
            {
                int count = (int)Math.Min(_numExperts, budget / layers.Count / expertBytes[l]);
                tiers[l] = Enumerable.Range(0, count).ToArray();
            }
            return tiers;
        }

        /// <summary>Count every layer's routes this load, the device-resident layers' too, so that a later load can rank them.</summary>
        private void RecordRoutingForALaterTier()
        {
            GgmlBasicOps.MoeRoutingRecordDevice(true);
            _recordingDeviceRoutes = true;
            Console.WriteLine($"[moe-offload] {Config.Architecture} (profiling): no routing profile covers this model yet " +
                $"({_routingProfilePath}); this load keeps the layer plan and records every layer's routing, so a later load " +
                $"keeps each layer's most-routed experts in VRAM once the busiest layer has {MoeRoutingProfile.MinimumRoutesPerLayer:N0} routes " +
                $"and every layer {MoeRoutingProfile.MinimumRoutesPerExpert} a routed expert.");
        }

        /// <summary>Unified memory: the experts stay within the Metal working set and what macOS can wire (see
        /// Qwen4ExpModel.PlanExpertPlacement, whose measurements set these bounds).</summary>
        private void PlanMetal(int n)
        {
            if (!GgmlBasicOps.TryGetDeviceMemoryInfo(out _, out long workingSet) || workingSet <= 0)
                return;
            long ram = (long)GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
            if (ram <= 0)
                return;
            var experts = new long[n];
            for (int l = 0; l < n; l++)
                experts[l] = _moeLayer[l] ? LayerExpertBytes(l) : 0;
            long other = AcceleratorBoundNonExpertBytes() + CacheBytes() + _pendingDraftBytes;
            long deviceExpertBytes = workingSet - Math.Max(GpuMemoryBudget.MinHeadroomBytes, workingSet / 16) - other - DeviceScratchBytes;
            // A model whose experts fit the working set and the 65% of the RAM a load may wire stays whole on the
            // accelerator: what macOS reports it can give is a moment's reading (just after another load it was 10.2 GB
            // of 51.5, the file's own pages still cached), and a fitting model offloaded on it decoded at a third of
            // the speed and computed its experts on the host (Qwen3.6-35B-A3B, 22 GB, M5 Pro).
            long allExperts = 0;
            foreach (long e in experts) allExperts += e;
            if (allExperts <= Math.Min(deviceExpertBytes, ram / 100 * 65 - other - DeviceScratchBytes))
                return;
            // Within what macOS can give without compressing, less max(7 GB, 15% of the RAM) for itself, and within 65%
            // of the RAM wired in all.
            long available = GgmlBasicOps.HostAvailableMemoryBytes();
            long keep = Math.Max(7_000_000_000L, ram / 100 * 15);
            long fits = Math.Min(ram / 100 * 65 - other - DeviceScratchBytes,
                available > 0 ? available - keep - DeviceScratchBytes - _pendingDraftBytes : long.MaxValue);
            if (fits < deviceExpertBytes)
                Console.WriteLine($"[moe-offload] {Config.Architecture}: experts on the accelerator stay within {Gb(Math.Max(0, fits))}: " +
                    $"65% of the RAM wired at most, and macOS can give {(available > 0 ? Gb(available) : "?")} without " +
                    $"compressing and keeps {Gb(keep)} (Metal working set {Gb(workingSet)}).");
            deviceExpertBytes = Math.Min(deviceExpertBytes, Math.Max(0, fits));

            int onDevice = PlanDeviceExpertLayers(experts, other, workingSet, ram);
            long layerPlanBytes = 0;
            for (int l = n - onDevice; l < n; l++) layerPlanBytes += experts[l];
            while (onDevice > 0 && layerPlanBytes > deviceExpertBytes)
                layerPlanBytes -= experts[n - onDevice--];
            if (onDevice >= n)
                return;
            // A tier puts a host seam in every MoE layer; whole layers only where offloaded. With nearly every layer
            // resident the whole-layer plan wins, with most offloaded the tier (TS_MOE_HOT_TIER=1 / =0 force either).
            bool preferLayers = !ExpertTiersForced() && (long)onDevice * 100 >= (long)n * 85;
            if (!preferLayers && TryPlanExpertTiers(layerPlanBytes, deviceExpertBytes, unified: true))
                return;
            // Offload the FIRST layers (llama.cpp's --n-cpu-moe order): a token ends on the accelerator.
            _expertOnHost = new bool[n];
            for (int l = 0; l < n - onDevice; l++) _expertOnHost[l] = _moeLayer[l];
            ReportExpertPlacement("planned", $"Metal working set {Gb(workingSet)}, RAM {Gb(ram)}; --n-cpu-moe N overrides");
            ConfigureHostExpertIo(HostExpertIoBudget(layerPlanBytes));
        }

        /// <summary>Every MoE layer at a host seam with its most-routed experts in an accelerator tier of
        /// <paramref name="layerPlanBytes"/> (fixed slots, and on unified memory window slots filled on demand).
        /// False keeps the whole-layer plan: tiers off, or no routing profile to rank the experts by.</summary>
        private bool TryPlanExpertTiers(long layerPlanBytes, long deviceExpertBytes, bool unified)
        {
            if (!ExpertTiersEnabled())
                return false;
            AttachRoutingProfile(Config.Architecture, _numExperts);
            if (_routingProfile == null)
                return false;
            int n = Config.NumLayers;
            var moeLayers = new List<int>(n);
            var expertBytes = new long[n];
            for (int l = 0; l < n; l++)
            {
                if (!_moeLayer[l] || !TryGetLayerExperts(l, out var gate, out var up, out var down))
                    continue;
                moeLayers.Add(l);
                expertBytes[l] = gate.PerExpertRawBytes + up.PerExpertRawBytes + down.PerExpertRawBytes;
            }
            if (moeLayers.Count == 0)
                return false;
            bool profiled = _routingProfile.CoversLayers(moeLayers);
            // Discrete VRAM has no host-writable window: without a profile its tiers would be empty. The layer plan stays,
            // and its resident layers hand their router ids to the same counters (they have no host seam), so the profile
            // saved at dispose covers every layer and the next load keeps each layer's most-routed experts in VRAM.
            // Page-locked copies of the experts outside the fixed slots give it one (SplitPinnedWindow), which also learns the
            // workload: then no profile is needed.
            long? tierOverride = ExpertTierBudgetOverride(Environment.GetEnvironmentVariable("TS_MOE_HOT_TIER_GB"));
            long pinnedWindow = 0, pinnedFixed = 0, hostRoom = 0;
            if (!unified)
            {
                hostRoom = PinnedExpertRoom();
                (pinnedFixed, pinnedWindow) = SplitPinnedWindow(tierOverride ?? Math.Min(layerPlanBytes, deviceExpertBytes), moeLayers,
                    expertBytes, hostRoom);
            }
            if (!profiled && !unified && pinnedWindow == 0)
            {
                RecordRoutingForALaterTier();
                return false;
            }
            if (!profiled && unified)
                Console.WriteLine($"[moe-offload] {Config.Architecture} (profiling): no routing profile covers this model yet " +
                    $"({_routingProfilePath}); this load gives every layer window slots only and records the routing.");
            _expertOnHost = new bool[n];
            foreach (int l in moeLayers) _expertOnHost[l] = true;

            long budget = pinnedWindow > 0 ? pinnedFixed : !profiled ? 0 : tierOverride ?? Math.Min(layerPlanBytes, deviceExpertBytes);
            if (profiled && unified && tierOverride == null)
                budget -= (long)(budget * WindowShare(Environment.GetEnvironmentVariable("TS_MOE_WINDOW_SHARE")));
            // On unified memory the explicitly read budget becomes each layer's window (a cold expert is read once into a
            // slot and computed on the accelerator); an eighth stays a host cache for routes wider than a window, which only the
            // host computes: where the accelerator takes every such span as its experts are read, next to nothing.
            long ioBudget = unified ? HostExpertIoBudget(budget) : 0;
            long hostCache = unified && ConveysEveryPromptSpan(moeLayers, ioBudget / moeLayers.Count) ? Math.Min(ioBudget / 8, ConveyedHostExpertCacheBytes)
                : Math.Max(ioBudget / 8, 1L << 30);
            bool explicitIo = unified && ConfigureHostExpertIo(hostCache);
            long windowBudget = explicitIo ? Math.Max(0, ioBudget - hostCache) : 0;
            int[][] tiers = profiled ? _routingProfile.SelectTiers(expertBytes, budget)
                : pinnedWindow > 0 ? UnrankedTiers(moeLayers, expertBytes, budget) : new int[n][];
            for (int l = 0; l < n; l++) tiers[l] ??= Array.Empty<int>();
            _placedTierExperts = tiers;
            long tierBytes = 0;
            foreach (int l in moeLayers) tierBytes += (long)tiers[l].Length * expertBytes[l];
            windowBudget = Math.Min(windowBudget, Math.Max(0, deviceExpertBytes - tierBytes));
            long perLayerWindow = pinnedWindow > 0 ? pinnedWindow : windowBudget / Math.Max(1, moeLayers.Count);
            RegisterExpertTiers(Config.Architecture, moeLayers, expertBytes, _numExperts, tiers, perLayerWindow, profiled, budget, hostRoom);
            return true;
        }

        /// <summary>The host expert cache beside tiers whose prompt spans the accelerator computes whole.</summary>
        internal const long ConveyedHostExpertCacheBytes = 256L << 20;

        /// <summary>Whether no span of these layers leaves a route to the host: a verify step's (up to 8 rows) fit a window of
        /// <paramref name="windowBytes"/>, and the accelerator takes every wider one's experts as they are read
        /// (<see cref="GgmlBasicOps.MoePromptConveyorRows"/>).</summary>
        private bool ConveysEveryPromptSpan(List<int> layers, long windowBytes)
        {
            const int verifyRows = 8;
            foreach (int l in layers)
            {
                if (!TryGetLayerExperts(l, out var gate, out var up, out var down) || up == null) return false;
                int rows = GgmlBasicOps.MoePromptConveyorRows(gate.GgmlType, up.GgmlType, down.GgmlType, (int)gate.PerExpertNe0,
                    (int)gate.PerExpertNe1, _numExperts, _expertsUsed);
                if (rows is 0 or > verifyRows + 1
                    || windowBytes < verifyRows * _expertsUsed * (gate.PerExpertRawBytes + up.PerExpertRawBytes + down.PerExpertRawBytes))
                    return false;
            }
            return layers.Count > 0;
        }

        /// <summary>RAM for explicitly read experts: <c>TS_HOST_MOE_IO_CACHE_GB</c>, or three quarters of what is left
        /// after the host reserve and everything wired for the accelerator.</summary>
        private long HostExpertIoBudget(long wiredExpertBytes)
        {
            if (HostExpertIoBudgetOverride(Environment.GetEnvironmentVariable("TS_HOST_MOE_IO_CACHE_GB")) is long requested)
                return requested;
            long ram = (long)GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
            long hostReserve = Math.Max(HostReserveFloorBytes, ram / 6);
            long wired = AcceleratorBoundNonExpertBytes() + CacheBytes() + DeviceScratchBytes + wiredExpertBytes;
            return Math.Max(0, (ram - hostReserve - wired) / 4 * 3);
        }

        /// <summary>Read the host layers' experts through the explicitly read host expert cache (Apple only).</summary>
        private bool ConfigureHostExpertIo(long budget)
        {
            bool anyHost = false;
            for (int l = 0; l < Config.NumLayers && !anyHost; l++)
                anyHost = _moeLayer[l] && IsExpertLayerOffloaded(l);
            if (!anyHost || budget <= 0 || !EnableHostExpertIo(budget))
                return false;
            Console.WriteLine($"[moe-offload] {Config.Architecture}: host experts are read with explicit I/O " +
                $"({Gb(budget)} host expert cache; TS_HOST_MOE_IO_CACHE_GB overrides, 0 reads the mapping).");
            return true;
        }

        private long LayerExpertBytes(int layer)
        {
            long bytes = 0;
            foreach (string part in new[] { "gate", "up", "down", "gate_up" })
                if (_stackedExpertWeights.TryGetValue($"blk.{layer}.ffn_{part}_exps.weight", out var w))
                    bytes += w.TotalRawBytes;
            return bytes;
        }

        /// <summary>The float weights whose first device bindings are still to come: every one but a host-only table (Flash
        /// Next's PLE table, where a checkpoint stores it as floats: it is read from the host, never bound).</summary>
        private long DeviceBoundFloatBytes()
        {
            long bytes = 0;
            foreach (var kv in _weights)
                if (!IsHostOnlyWeight(kv.Key)) bytes = checked(bytes + kv.Value.Storage.ByteLength);
            return bytes;
        }

        /// <summary>Every weight the accelerator binds besides the trunk's routed experts (a draft layer's experts
        /// are resident).</summary>
        private long AcceleratorBoundNonExpertBytes()
        {
            long bytes = 0;
            foreach (var kv in _quantWeights)
            {
                if (_stackedExpertMemberNames.Contains(kv.Key) || MoeCpuOffloadConfig.IsRoutedExpertWeightName(kv.Key) || IsHostOnlyWeight(kv.Key))
                    continue;
                bytes += kv.Value.RawBytes;
            }
            foreach (var kv in _weights)
                if (!IsHostOnlyWeight(kv.Key)) bytes += kv.Value.Storage.ByteLength;
            return bytes + DraftLayerExpertBytes();
        }

        /// <summary>The routed experts of the draft layers, which are resident whatever the plan leaves of the trunk's: none of the trunk's layers
        /// has them, nor do the file-backed weights that wait for their upload (<see cref="ModelBase.DeferredWeightFileBytes"/>). Left out of the
        /// GGML devices' plans, Mistral 5's MTP head took 1.7 GB of the room that they had given to the trunk's experts.</summary>
        private long DraftLayerExpertBytes()
        {
            long bytes = 0;
            for (int l = Config.NumLayers; l < TotalLayers; l++) bytes += LayerExpertBytes(l);
            return bytes;
        }

        /// <summary>The attention caches a sequence takes at the cells the load planned (<see cref="_plannedCacheCells"/>: an explicit
        /// window whole), or as allocated where they are larger. The primary itself may start smaller
        /// (<see cref="PrimaryCacheAllocationLength"/>); the experts still leave a request's slot this room.</summary>
        private long CacheBytes()
        {
            long bytes = 0;
            if (_cacheK == null) return 0;
            int cells = Math.Max(_cacheCapacity, _plannedCacheCells);
            for (int e = 0; e < _cacheK.Length; e++)
                for (int r = 0; _cacheK[e] != null && r < _cacheK[e].Length; r++)
                    bytes += Bytes(_cacheK[e][r], e) + Bytes(_cacheV[e]?[r], e);   // an extra key cache has no V
            return bytes;

            long Bytes(Tensor t, int e) => t == null ? 0
                : cells <= _cacheCapacity ? t.Storage.ByteLength : t.Storage.ByteLength / Math.Max(1, t.Sizes[1]) * CacheCells(e, cells);
        }

        /// <summary>Tests: <see cref="CacheBytes"/>.</summary>
        internal long PlannedCacheBytesForTests => CacheBytes();

        private void ReportExpertPlacement(string how, string detail)
        {
            int n = _expertOnHost.Length, onHost = 0;
            long hostBytes = 0, deviceBytes = 0;
            for (int l = 0; l < n; l++)
            {
                long b = _moeLayer[l] ? LayerExpertBytes(l) : 0;
                if (_expertOnHost[l]) { onHost++; hostBytes += b; }
                else deviceBytes += b;
            }
            if (onHost == 0)
                return;
            Console.WriteLine($"[moe-offload] {Config.Architecture} ({how}): routed experts of {onHost} of {n} layers run on the " +
                $"host from the GGUF mapping ({Gb(hostBytes)} read on demand); the accelerator holds {Gb(deviceBytes)} of experts" +
                (detail != null ? $". {detail}." : "."));
        }

        private static string Gb(long bytes) => $"{bytes / 1e9:F1} GB";
    }
}
