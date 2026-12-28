// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using TensorSharp.GGML;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// Accelerator expert tiers for host-offloaded routed experts, for every family on the GGML
    /// backends (first built for Qwen 3.8 Flash Next). An offloaded layer runs its routed experts
    /// at a host seam; the routes whose expert sits in the layer's tier run on the accelerator
    /// from a compact copy (ggml_ops_moe_hot_tier.cpp): fixed slots hold the layer's most-routed
    /// experts, ranked by a <see cref="MoeRoutingProfile"/> collected at the seams of earlier
    /// loads, and - on unified memory - window slots are filled on demand by explicit reads, least
    /// recently used first. The native side adapts fixed slots to the conversation, reads the next
    /// layer's predicted misses ahead and skips missed low-rank routes (route-tail skip).
    ///
    /// <para><c>TS_MOE_HOT_TIER=0</c> keeps every offloaded route on the host;
    /// <c>TS_MOE_HOT_TIER_GB</c> sets the fixed-slot budget; <c>TS_MOE_WINDOW_SHARE</c> the share
    /// of a unified-memory budget given to window slots.</para>
    /// </summary>
    public abstract partial class ModelBase
    {
        private protected MoeRoutingProfile _routingProfile;

        /// <summary>Per layer, the experts its accelerator tier holds in fixed slots (null for a
        /// layer without a tier). The host serves every other route of an offloaded layer.</summary>
        private protected int[][] _tierExperts;
        private protected string _routingProfilePath;
        private bool _routingProfileExitHook;
        private int _routingProfileExperts;
        // Accelerator-resident layers' graphs also count their routing: a discrete-VRAM plan
        // without a covering profile records it for the next load.
        private protected bool _recordingDeviceRoutes;

        /// <summary>Window slots the registered tiers fill on demand (0 without tiers or on discrete VRAM).</summary>
        private protected int _tierWindowSlots;

        internal static bool ExpertTiersEnabled()
            => Environment.GetEnvironmentVariable("TS_MOE_HOT_TIER") is not "0";

        /// <summary><c>TS_MOE_HOT_TIER=1</c>: the automatic plan keeps the tier where it would otherwise take whole layers
        /// (ggml_metal when most layers fit whole).</summary>
        internal static bool ExpertTiersForced()
            => Environment.GetEnvironmentVariable("TS_MOE_HOT_TIER") is "1";

        internal static long? ExpertTierBudgetOverride(string value)
            => double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double gb)
               && gb >= 0 && gb < 1e6 ? (long)(gb * 1e9) : null;

        /// <summary>The share of a unified-memory tier budget given to window slots (least recently used, filled as the
        /// text routes) instead of profile-ranked fixed slots. The profile ranks experts over other prompts; the window
        /// follows this one. ISTA Q2_0 on the 48 GB M5 Pro, the same 25 GB either way: 0.3 GB of window (what the fixed
        /// slots left) read 26-47 missed experts a 4-row verify pass and computed up to 13 routes on the host, 3.1 GB
        /// (this share) read 14-19 and none on the host - the pass 52.8-59.0 -> 49.4-51.0 ms, a 1-row step 32.5-33.9 ->
        /// 31.9-32.5 ms. <c>TS_MOE_WINDOW_SHARE</c> (0 to 0.9) sets it; an explicit <c>TS_MOE_HOT_TIER_GB</c> keeps its
        /// own split (the window gets what the fixed slots leave).</summary>
        internal const double DefaultWindowShare = 0.12;

        internal static double WindowShare(string value)
            => double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double share)
               && share >= 0 && share <= 0.9 ? share : DefaultWindowShare;

        /// <summary>Host memory a load leaves beside the experts it packs into page-locked memory for pinned windows: the
        /// process, the OS, and the page cache the file's host-only tables are read through. A twelfth of what is available, 4 to
        /// 8 GiB: a serving process took 3 to 4 GiB of its own beside DeepSeek V4.1's experts in a 57.7 GiB container, where a flat
        /// 8 GiB left 6.5 unused and some 370 more experts in the file.</summary>
        internal static long PinnedExpertReserve(long available) => Math.Clamp(available / 12, 4L << 30, 8L << 30);

        /// <summary>Host memory left beside the page-locked places where they do not hold every expert: the cells a prompt span's
        /// file experts are read into, its own and the next span's ahead of it (kSpanCellBytes, ggml_ops_moe_pinned_window.cpp).</summary>
        internal const long PinnedSpanCells = 1L << 30;

        /// <summary>Layers whose experts outside the tier's fixed slots are packed into page-locked host memory: the device
        /// copies a step's missed experts into the tier's window from there and streams a prompt span's from there
        /// (ggml_ops_moe_pinned_window.cpp), so their file ranges are neither warmed nor page-locked. Null: none.</summary>
        private bool[] _pinnedExpertLayers;

        private protected bool HasPinnedExperts(int layer) => _pinnedExpertLayers?[layer] == true;

        /// <summary>Tests: whether any layer's experts are packed into page-locked memory.</summary>
        internal bool HasPinnedExpertsForTests => _pinnedExpertLayers != null;

        /// <summary>
        /// The window of a discrete device's tiers: how a budget of <paramref name="budget"/> bytes over
        /// <paramref name="layers"/> layers splits into fixed slots and a window of <paramref name="share"/> of it, at least
        /// two rows' routes a layer. (budget, 0), no window, where the share is 0, the window would take more than half, or
        /// <paramref name="hostRoom"/> does not hold a page-locked copy of the experts outside the fixed slots: every one, or -
        /// where the missing ones can be read from the model file (<paramref name="fromFile"/>) - at least twice the window's.
        /// </summary>
        internal static (long Fixed, long PerLayerWindow) SplitPinnedWindow(long budget, int layers, long allExperts,
            long largestExpert, int expertsUsed, double share, long hostRoom, bool fromFile)
        {
            if (budget <= 0 || layers <= 0 || share <= 0 || largestExpert <= 0)
                return (budget, 0);
            long perLayer = Math.Max((long)(budget * share) / layers, 2L * expertsUsed * largestExpert);
            long window = perLayer * layers;
            long copies = allExperts - (budget - window);
            if (window > budget / 2 || (fromFile ? Math.Min(copies, 2 * window) : copies) > hostRoom)
                return (budget, 0);
            return (budget - window, perLayer);
        }

        /// <summary>Whether a pinned window's experts can be read from the model file as steps route to them
        /// (ggml_ops_file_batches.cpp), so that the host needs no copy of each.</summary>
        internal static bool PinnedWindowReadsFiles => OperatingSystem.IsLinux();

        /// <summary>
        /// How many experts each of <paramref name="layers"/> keeps in page-locked memory, of the ones outside its fixed slots
        /// (<paramref name="tiers"/>), where <paramref name="room"/> bytes hold them in all: every one if they fit, else a floor of
        /// <paramref name="least"/> a layer and then the most routed over all layers by <paramref name="counts"/> (null: an equal
        /// share). The others stay in the file.
        /// </summary>
        internal static int[] PinnedExpertPlaces(IReadOnlyList<int> layers, int[][] tiers, long[] expertBytes, int numExperts,
            long room, int least, Func<int, ulong[]> counts)
        {
            var places = new int[expertBytes.Length];
            long all = 0, taken = 0;
            foreach (int l in layers) all += (numExperts - (long)tiers[l].Length) * expertBytes[l];
            foreach (int l in layers)
            {
                int cold = numExperts - tiers[l].Length;
                places[l] = all <= room ? cold : Math.Min(cold, least);
                taken += places[l] * expertBytes[l];
            }
            if (all <= room) return places;
            var order = new List<(ulong Count, int Rank, int Layer)>();
            foreach (int l in layers)
            {
                var held = new HashSet<int>(tiers[l]);
                ulong[] routed = counts?.Invoke(l);
                ulong[] cold = Enumerable.Range(0, numExperts).Where(e => !held.Contains(e)).Select(e => routed?[e] ?? 0UL)
                    .OrderByDescending(c => c).ToArray();
                for (int r = places[l]; r < cold.Length; r++) order.Add((cold[r], r, l));
            }
            // (Equal counts: the lower rank first, so that layers without counts share the room evenly.)
            order.Sort((a, b) => a.Count != b.Count ? b.Count.CompareTo(a.Count) : a.Rank != b.Rank ? a.Rank.CompareTo(b.Rank) : a.Layer.CompareTo(b.Layer));
            foreach (var (_, _, l) in order)
            {
                if (taken + expertBytes[l] > room) break;
                taken += expertBytes[l];
                places[l]++;
            }
            return places;
        }

        /// <summary>Pack <paramref name="places"/> of layer <paramref name="layer"/>'s experts outside <paramref name="tier"/> into
        /// page-locked host memory, the most-routed first (the window opens with those); the file keeps the rest. 0 where the host
        /// could not lock it.</summary>
        private long PackPinnedExperts(string family, int layer, int[] tier, int numExperts, int places, bool profiled,
            StackedExpertWeights gate, StackedExpertWeights up, StackedExpertWeights down)
        {
            var held = new HashSet<int>(tier);
            var cold = new List<int>(numExperts - tier.Length);
            for (int e = 0; e < numExperts; e++)
                if (!held.Contains(e)) cold.Add(e);
            if (profiled)
            {
                ulong[] counts = _routingProfile.Counts(layer).ToArray();
                cold.Sort((a, b) => counts[a] != counts[b] ? counts[b].CompareTo(counts[a]) : a.CompareTo(b));
            }
            long bytes = GgmlBasicOps.MoeHostPlacesPack(gate.Data, up.Data, down.Data, gate.TotalRawBytes, up.TotalRawBytes,
                down.TotalRawBytes, numExperts, cold.ToArray(), Math.Min(places, cold.Count), profiled, dropSourcePages: true);
            if (bytes <= 0)
                Console.Error.WriteLine($"[moe-offload] {family}: layer {layer}'s host experts are not packed into page-locked memory " +
                    $"({GgmlBasicOps.LastNativeError()}); the host computes what its tier does not hold.");
            return bytes;
        }

        /// <summary>The kinds of routed-expert stack a layer stores, as its tensors name them (<c>blk.N.ffn_KIND_exps.weight</c>):
        /// gate, up and down, or a fused [gate | up] with down (Gemma 4's and Inkling 2's <c>ffn_gate_up_exps</c>).</summary>
        private static readonly string[] s_expertStackKinds = { "gate", "up", "gate_up", "down" };

        /// <summary>
        /// Layer <paramref name="layer"/>'s routed-expert stacks under whichever names its family stores them, with their
        /// tensors' names. What <see cref="TryGetLayerExperts"/> answers only for a layer of separate gate, up and down
        /// stacks: for what treats every stack alike (reading them into the page cache, making them resident).
        /// </summary>
        private protected IEnumerable<(string Name, StackedExpertWeights Stack)> LayerExpertStacks(int layer)
        {
            if (_stackedExpertWeights == null) yield break;
            foreach (string kind in s_expertStackKinds)
            {
                string name = $"blk.{layer}.ffn_{kind}_exps.weight";
                if (_stackedExpertWeights.TryGetValue(name, out StackedExpertWeights stack) && stack != null)
                    yield return (name, stack);
            }
        }

        private protected bool TryGetLayerExperts(int layer, out StackedExpertWeights gate, out StackedExpertWeights up,
            out StackedExpertWeights down)
        {
            up = down = null;
            gate = null;
            return _stackedExpertWeights != null
                && _stackedExpertWeights.TryGetValue($"blk.{layer}.ffn_gate_exps.weight", out gate)
                && _stackedExpertWeights.TryGetValue($"blk.{layer}.ffn_up_exps.weight", out up)
                && _stackedExpertWeights.TryGetValue($"blk.{layer}.ffn_down_exps.weight", out down);
        }

        /// <summary>Find (or start) this model's routing profile and zero the native counters,
        /// so what is saved at dispose is exactly this load's routing. <paramref name="architectureId"/>
        /// is part of the profile's identity: keep it stable, or earlier profiles stop matching.</summary>
        private protected void AttachRoutingProfile(string architectureId, int numExperts)
        {
            if (_routingProfile != null || IsTensorParallel || numExperts <= 0)
                return;
            int n = Config.NumLayers;
            string identity = MoeRoutingProfile.IdentityFor(ModelFilePaths, architectureId, n, numExperts);
            string path = identity == null ? null : MoeRoutingProfile.PathFor(identity);
            if (path == null)
                return;
            _routingProfilePath = path;
            _routingProfileExperts = numExperts;
            _routingProfile = MoeRoutingProfile.TryLoad(path, identity, n, numExperts)
                ?? new MoeRoutingProfile(identity, n, numExperts);
            ForgetRoutes();
            if (!_routingProfileExitHook)
            {
                // A CLI run can end without disposing the model; the counters are in native
                // memory, so harvest them while it still exists.
                AppDomain.CurrentDomain.ProcessExit += OnProcessExitSaveRoutingProfile;
                _routingProfileExitHook = true;
            }
        }

        private void OnProcessExitSaveRoutingProfile(object sender, EventArgs e) => SaveRoutingProfile();

        /// <summary>Merge this load's routing into the profile file. Re-reads the file first so
        /// concurrent processes on the same model add up rather than overwrite each other. Never
        /// throws: a profile is an optimization.</summary>
        private protected void SaveRoutingProfile()
        {
            if (_routingProfile == null || _routingProfilePath == null || _runsMadeUpTokens)
                return;
            try
            {
                int n = Config.NumLayers;
                int experts = _routingProfileExperts;
                MoeRoutingProfile merged = null;
                for (int l = 0; l < n; l++)
                {
                    if (!TryGetLayerExperts(l, out var gate, out _, out _))
                        continue;
                    ulong[] counts = GgmlBasicOps.MoeRoutingCounts(gate.Data);
                    if (counts == null || counts.Length != experts)
                        continue;
                    ulong sum = 0;
                    foreach (ulong c in counts) sum += c;
                    if (sum == 0)
                        continue;
                    merged ??= MoeRoutingProfile.TryLoad(_routingProfilePath, _routingProfile.Identity, n, experts)
                        ?? new MoeRoutingProfile(_routingProfile.Identity, n, experts);
                    merged.Add(l, counts);
                    GgmlBasicOps.MoeRoutingReset(gate.Data);
                }
                if (merged != null && merged.TrySave(_routingProfilePath))
                    _routingProfile = merged;
            }
            catch (Exception ex) when (ex is OverflowException or InvalidOperationException or DllNotFoundException
                or EntryPointNotFoundException)
            {
                Console.Error.WriteLine($"[moe-offload] routing profile not saved: {ex.Message}");
            }
        }

        private bool _runsMadeUpTokens;

        /// <summary>
        /// Run what feeds the model tokens of its own: the warm-up of the kernels, and the timing of the steps that a speculation
        /// takes. The routing profile leaves their routes out. They are of no text, and on Qwen3.8-Flash-Next enough to cover a
        /// profile by themselves: the next start read 19 GB of the experts they had met into its tier.
        /// </summary>
        private protected void WithoutCountingRoutes(Action run)
        {
            if (_runsMadeUpTokens || _routingProfile == null)
            {
                run();
                return;
            }
            SaveRoutingProfile();   // (what was counted before is of the workload)
            _runsMadeUpTokens = true;
            try { run(); }
            finally
            {
                _runsMadeUpTokens = false;
                ForgetRoutes();
            }
        }

        private void ForgetRoutes()
        {
            for (int l = 0; l < Config.NumLayers; l++)
                if (TryGetLayerExperts(l, out var gate, out _, out _))
                    GgmlBasicOps.MoeRoutingReset(gate.Data);
        }

        /// <summary>Report the tier statistics (<c>TS_MOE_TIER_STATS=1</c>), save the profile and
        /// stop recording. Call before the stacked experts are released.</summary>
        private protected void DetachRoutingProfile()
        {
            if (IsGgmlBackend && Environment.GetEnvironmentVariable("TS_MOE_TIER_STATS") == "1")
            {
                var t = GgmlBasicOps.MoeHotTierStats();
                var io = GgmlBasicOps.HostExpertIoStats();
                Console.Error.WriteLine($"[moe-offload] tier slots: {t.Hits} hits, {t.Misses} window reads " +
                    $"({t.Deferred} in the background), {t.Overflow} overflow steps; host cache: {io.Hits} hits, " +
                    $"{io.Misses} misses, {io.ReadBytes / 1e9:F1} GB read.");
                var ahead = GgmlBasicOps.MoeTierPrefetchStats();
                if (ahead.Reads > 0)
                    Console.Error.WriteLine($"[moe-offload] read-ahead: {ahead.Reads} predicted experts read, {ahead.Hits} of them routed by the next layer.");
                var w = GgmlBasicOps.MoePinnedWindowCounters();
                if (w.Fills > 0)
                    Console.Error.WriteLine($"[moe-offload] page-locked copies: {w.Fills} window fills, {w.Exchanges} role exchanges, " +
                        $"{w.SpanExperts} experts streamed for {w.Spans} prompt spans ({w.SpanBytes / 1e9:F1} GB); from the model file " +
                        $"{w.StepReads} experts for steps that waited, {w.AheadReads} read ahead ({w.AheadRouted} routed), {w.SpanReads} for spans " +
                        $"({w.SpanAheadRouted} of them read ahead, of {w.SpanAheadReads}).");
            }
            SaveRoutingProfile();
            if (_recordingDeviceRoutes)
            {
                GgmlBasicOps.MoeRoutingRecordDevice(false);
                _recordingDeviceRoutes = false;
            }
            if (_routingProfileExitHook)
            {
                AppDomain.CurrentDomain.ProcessExit -= OnProcessExitSaveRoutingProfile;
                _routingProfileExitHook = false;
            }
            _routingProfile = null;
        }

        /// <summary>Free this model's accelerator tiers; its graphs are already gone.</summary>
        private protected void ReleaseExpertTiers()
        {
            if (!IsGgmlBackend || _stackedExpertWeights == null)
                return;
            for (int l = 0; l < Config.NumLayers; l++)
                if (TryGetLayerExperts(l, out var gate, out _, out _))
                    GgmlBasicOps.MoeHotTierRelease(gate.Data);
            _pinnedExpertLayers = null;
        }

        /// <summary>
        /// Read every fixed slot's expert slices into the page cache with parallel large reads
        /// before the tiers copy them. The native fill faults its sources in on 16 threads, a page
        /// at a time; on a network mount each fault is a round trip: measured on a geesefs mount,
        /// the 23.0 GB tier of Qwen3.8-Flash-Next took 363 s that way (~63 MB/s).
        /// </summary>
        private protected void WarmTierExperts(string family, List<int> layers, int[][] tiers)
        {
            if (_gguf == null)
                return;
            var ranges = new List<(IntPtr Pointer, long Bytes)>();
            foreach (int l in layers)
            {
                if (tiers[l].Length == 0 || !TryGetLayerExperts(l, out var gate, out var up, out var down))
                    continue;
                foreach (var w in new[] { gate, up, down })
                {
                    long per = w.PerExpertRawBytes;
                    foreach (int e in tiers[l])
                        ranges.Add((w.Data + (nint)(e * per), per));
                }
            }
            if (ranges.Count == 0)
                return;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            int threads = GgufFile.DefaultWarmThreads();
            long read = _gguf.WarmMappedRanges(ranges, threads);
            if (sw.Elapsed.TotalSeconds >= 1)
                Console.WriteLine($"[moe-offload] {family}: read the accelerator tier's experts ({TierGb(read)}) in " +
                    $"{sw.Elapsed.TotalSeconds:F1}s with {threads} parallel reads.");
        }

        /// <summary>
        /// Register each layer's tier: <paramref name="tiers"/>[l] in fixed slots plus up to
        /// <paramref name="perLayerWindowBytes"/> of window slots. Returns the number of layers
        /// tiered; a layer whose tier the native side declines keeps every route on the host.
        /// </summary>
        private protected int RegisterExpertTiers(string family, List<int> moeLayers, long[] expertBytes, int numExperts,
            int[][] tiers, long perLayerWindowBytes, bool profiled, long budget, long pinnedRoom = 0)
        {
            int n = Config.NumLayers;
            WarmTierExperts(family, moeLayers, tiers);
            if (moeLayers.Sum(l => (numExperts - (long)tiers[l].Length) * expertBytes[l]) > pinnedRoom)
                pinnedRoom -= Math.Min(pinnedRoom / 4, PinnedSpanCells);
            int[] places = perLayerWindowBytes > 0 && _backend == BackendType.GgmlCuda
                ? PinnedExpertPlaces(moeLayers, tiers, expertBytes, numExperts, pinnedRoom,
                    (int)Math.Min(numExperts, 2 * (perLayerWindowBytes / expertBytes[moeLayers[0]])),
                    profiled ? l => _routingProfile.Counts(l).ToArray() : null)
                : null;
            int inFile = 0;
            // A layer split registers its stages' layers one device after another.
            _tierExperts ??= new int[n][];
            int tiered = 0, experts = 0, windowSlots = 0;
            long bytes = 0, windowBytes = 0, pinned = 0;
            double covered = 0;
            var packing = new System.Diagnostics.Stopwatch();
            foreach (int l in moeLayers)
            {
                int[] tier = tiers[l];
                int window = (int)Math.Min(numExperts - tier.Length, perLayerWindowBytes / expertBytes[l]);
                if ((tier.Length == 0 && window == 0) || !TryGetLayerExperts(l, out var gate, out var up, out var down))
                    continue;
                // A discrete device's window is filled from page-locked copies of the experts its fixed slots do not hold.
                long packed = 0;
                if (window > 0 && _backend == BackendType.GgmlCuda)
                {
                    packing.Start();
                    packed = PackPinnedExperts(family, l, tier, numExperts, places[l], profiled, gate, up, down);
                    packing.Stop();
                    if (packed <= 0) window = 0;
                    if (tier.Length == 0 && window == 0) continue;
                }
                if (!GgmlBasicOps.MoeHotTierRegister(gate.Data, up.Data, down.Data,
                        gate.GgmlType, up.GgmlType, down.GgmlType,
                        gate.TotalRawBytes, up.TotalRawBytes, down.TotalRawBytes,
                        numExperts, tier, window, releaseSourcePages: true))
                {
                    Console.Error.WriteLine($"[moe-offload] {family}: layer {l} keeps every route on the host " +
                        $"(accelerator tier not created: {GgmlBasicOps.LastNativeError()})");
                    continue;
                }
                tiered++;
                if (packed > 0)
                {
                    (_pinnedExpertLayers ??= new bool[n])[l] = true;
                    pinned += packed;
                    inFile += numExperts - tier.Length - places[l];
                }
                _tierExperts[l] = tier;
                experts += tier.Length;
                bytes += tier.Length * expertBytes[l];
                windowSlots += window;
                windowBytes += window * expertBytes[l];
                if (profiled)
                {
                    ReadOnlySpan<ulong> counts = _routingProfile.Counts(l);
                    ulong hit = 0;
                    foreach (int e in tier) hit += counts[e];
                    covered += (double)hit / _routingProfile.Routes(l);
                }
            }
            _tierWindowSlots += windowSlots;
            Console.WriteLine($"[moe-offload] {family} (tiered): all {moeLayers.Count} layers' routed experts run at " +
                $"a host seam; {tiered} layers keep their most-routed experts on the accelerator ({experts} experts, " +
                $"{TierGb(bytes)} of a {TierGb(budget)} budget) covering {covered / Math.Max(1, moeLayers.Count) * 100:F1}% " +
                $"of profiled routes, plus {windowSlots} window slots ({TierGb(windowBytes)}) " +
                $"filled on demand. Profile: {_routingProfilePath}.");
            if (pinned > 0)
                Console.WriteLine($"[moe-offload] {family}: packed {(inFile > 0 ? "the next most-routed" : "the other")} experts ({TierGb(pinned)}) into page-locked host memory in " +
                    $"{packing.Elapsed.TotalSeconds:F1}s; the device copies a step's missed experts into its window from there and computes every route." +
                    (inFile > 0 ? $" {inFile} experts stay in the model file: a step that routes to one reads it into the place used longest ago." : ""));
            return tiered;
        }

        /// <summary>Test hook: give every offloaded layer a tier holding experts 0..fixed-1 plus
        /// <paramref name="windowPerLayer"/> window slots (a pinned window's with <paramref name="placesPerLayer"/> page-locked
        /// copies at most, the other experts in the file). Call before the first forward. Returns the
        /// number of layers tiered.</summary>
        internal int RegisterExpertTiersForTests(int fixedPerLayer, int windowPerLayer, int placesPerLayer = int.MaxValue)
        {
            int tiered = 0;
            for (int l = 0; l < Config.NumLayers; l++)
            {
                if (!IsExpertLayerOffloaded(l) || !TryGetLayerExperts(l, out var gate, out var up, out var down))
                    continue;
                EnterStageOfLayer(l);
                int numExperts = gate.NumExperts;
                int fixedCount = Math.Clamp(fixedPerLayer, 0, numExperts);
                int window = Math.Clamp(windowPerLayer, 0, numExperts - fixedCount);
                var ids = new int[fixedCount];
                for (int i = 0; i < ids.Length; i++) ids[i] = i;
                if (window > 0 && _backend == BackendType.GgmlCuda
                    && PackPinnedExperts("test", l, ids, numExperts, placesPerLayer, profiled: false, gate, up, down) > 0)
                    (_pinnedExpertLayers ??= new bool[Config.NumLayers])[l] = true;
                if (GgmlBasicOps.MoeHotTierRegister(gate.Data, up.Data, down.Data,
                        gate.GgmlType, up.GgmlType, down.GgmlType,
                        gate.TotalRawBytes, up.TotalRawBytes, down.TotalRawBytes,
                        numExperts, ids, window, releaseSourcePages: false))
                    tiered++;
            }
            EnterStageOfLayer(0);
            return tiered;
        }

        /// <summary>Makes the device of <paramref name="layer"/>'s stage the active one (a layer split's; else nothing).</summary>
        private protected virtual void EnterStageOfLayer(int layer) { }

        /// <summary>Test hook: the prompt-width cold-route mode on this model's tiers (0 off, 1 split, 2 host, 3 device, 4 the
        /// whole-stack stream or the conveyor by measure, -1 the default). Returns the number of tiers set.</summary>
        internal int SetExpertTierPromptModeForTests(int mode)
        {
            int set = 0;
            for (int l = 0; l < Config.NumLayers; l++)
                if (TryGetLayerExperts(l, out var gate, out _, out _) && GgmlBasicOps.MoeHotTierSetPromptMode(gate.Data, mode))
                    set++;
            return set;
        }

        /// <summary>Whether layer <paramref name="layer"/>'s routed experts run at a host seam (the
        /// family's offload plan; <c>--n-cpu-moe</c> / <c>--cpu-moe</c> by default).</summary>
        private protected virtual bool IsExpertLayerOffloaded(int layer) => MoeOffload.IsLayerOnCpu(layer);

        /// <summary>
        /// Whether any layer's routed experts run at a host seam (offloaded or tiered layers): the model runs past its
        /// accelerator's memory, and what else stays resident beside it (a vision tower's device copies) comes out of the
        /// memory its host experts are read through.
        /// </summary>
        internal bool ServesExpertsFromHost
        {
            get
            {
                if (Config == null) return false;
                for (int l = 0; l < Config.NumLayers; l++)
                    if (IsExpertLayerOffloaded(l)) return true;
                return false;
            }
        }

        /// <summary>Test hook: the native routing counters of layer <paramref name="layer"/>.</summary>
        internal ulong[] RoutingCountsForTests(int layer)
            => TryGetLayerExperts(layer, out var gate, out _, out _) ? GgmlBasicOps.MoeRoutingCounts(gate.Data) : null;

        /// <summary>Test hook: record (or stop recording) accelerator-resident layers' routing.</summary>
        internal void RecordDeviceRoutesForTests(bool on)
        {
            ForgetRoutes();
            GgmlBasicOps.MoeRoutingRecordDevice(on);
            _recordingDeviceRoutes = on;
        }

        private static string TierGb(long bytes) => $"{bytes / 1e9:F1} GB";

        /// <summary>What the load-time locking of the tiered layers' expert stacks did
        /// (<see cref="LockTieredStacksForPromptStreaming"/>): tiered layers it looked at, layers locked, layers whose stream
        /// does not fit the room the serving allocations leave, layers the pin budget (or the driver) left unlocked, the bytes
        /// locked, the seconds taken; the largest stream plan's required bytes, the least free bytes a plan read, and the
        /// reserve taken from them.</summary>
        internal readonly record struct TierStreamLockSummary(int Tiered, int Locked, int DoesNotFit, int NotLocked, long Bytes,
            double Seconds, long Required, long Free, long Reserve);

        /// <summary>The load's <see cref="TierStreamLockSummary"/> (null where the load locked nothing: no tiers, another
        /// backend, the choice forced off).</summary>
        internal TierStreamLockSummary? TierStreamLockForTests { get; private set; }

        /// <summary>
        /// Page-lock the tiered layers' expert stacks at load, before the model serves, where their prompt spans' whole-stack
        /// stream fits the room the serving allocations will leave (TSGgml_MoeTierStreamPrelock: the per-span choice's own memory
        /// plan, for a span of <paramref name="rows"/> rows, against the device's free bytes now less
        /// <paramref name="reserveBytes"/> - what the runtime still allocates beside the stream: its step graphs and the caches'
        /// growth). The stream's own buffer does not exist yet; it is part of what must fit. The stream copies a span's routed
        /// experts from page-locked host memory; locked on the stream's first span instead, the first request after a launch
        /// paid it on its critical path: Qwen4-35B-A3B UD-Q4_K_M with the 16 GB tiered plan on an RTX A5000 (driver
        /// 595.112.07, which copies the locked pages of the read-only mapping, ~0.5 s/GiB), 17.7 GiB of stacks, 200-660 ms a
        /// layer: the first 1,885-token request's TTFT 11.1-13.3 s against 5.0-5.5 s with the conveyor. Planned against the
        /// room the load saw, DeepSeek V4.1 on an A40 locked 9 layers (27.1 GiB, the pin budget) whose stream then found no
        /// room once the caches and graphs existed (3,485 MiB required against 309 free and 3,165 reusable). Only on ggml_cuda
        /// with the choice on (TS_HOST_MOE_PROMPT_COLD unset), one device. The pin budget's rails hold: once it stops pinning,
        /// the remaining layers stay unlocked. Synchronous: no thread outlives the load.
        /// </summary>
        private protected void LockTieredStacksForPromptStreaming(string family, int rows, int expertsUsed, long reserveBytes)
        {
            TierStreamLockForTests = null;
            if (_backend != BackendType.GgmlCuda || _tierExperts == null || _stackedExpertWeights == null || rows <= 0
                || expertsUsed <= 0 || reserveBytes < 0)
                return;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            int tiered = 0, locked = 0, noFit = 0, notLocked = 0;
            long bytes = 0, required = 0, free = long.MaxValue;
            for (int l = 0; l < _tierExperts.Length; l++)
            {
                if (_tierExperts[l] == null || HasPinnedExperts(l) || !TryGetLayerExperts(l, out var gate, out var up, out var down))
                    continue;
                var r = GgmlBasicOps.MoeTierStreamPrelock(gate.Data, up.Data, down.Data, gate.GgmlType, up.GgmlType, down.GgmlType,
                    gate.PerExpertNe0, gate.PerExpertNe1, gate.TotalRawBytes, up.TotalRawBytes, down.TotalRawBytes, gate.NumExperts,
                    Math.Min(expertsUsed, gate.NumExperts), rows, reserveBytes);
                switch (r.Result)
                {
                    case GgmlBasicOps.MoeTierStreamPrelockResult.NotApplicable:
                        continue;
                    case GgmlBasicOps.MoeTierStreamPrelockResult.Error:
                        Console.Error.WriteLine($"[moe-offload] {family}: layer {l}'s expert stacks were not page-locked for prompt " +
                            $"streaming ({GgmlBasicOps.LastNativeError()}); its prompt spans choose as they come.");
                        tiered++;
                        notLocked++;
                        continue;
                    case GgmlBasicOps.MoeTierStreamPrelockResult.Locked:
                        locked++;
                        break;
                    case GgmlBasicOps.MoeTierStreamPrelockResult.DoesNotFit:
                        noFit++;
                        break;
                    default:
                        notLocked++;
                        break;
                }
                tiered++;
                bytes += r.LockedBytes;
                if (r.Required > 0) required = Math.Max(required, r.Required);
                if (r.Free > 0) free = Math.Min(free, r.Free);
            }
            if (tiered == 0)
                return;
            if (free == long.MaxValue) free = 0;
            double seconds = sw.Elapsed.TotalSeconds;
            TierStreamLockForTests = new TierStreamLockSummary(tiered, locked, noFit, notLocked, bytes, seconds, required, free, reserveBytes);
            if (locked > 0)
                Console.WriteLine($"[moe-offload] {family}: page-locked {bytes / (double)(1L << 30):F1} GiB of {locked} of {tiered} " +
                    $"tiered layers' expert stacks for prompt streaming in {seconds:F1} s (TS_HOST_MOE_PROMPT_COLD=device turns the " +
                    "stream off)");
            if (noFit + notLocked > 0)
                Console.WriteLine($"[moe-offload] {family}: {noFit + notLocked} of {tiered} tiered layers' expert stacks were not " +
                    "page-locked at load: " +
                    (noFit > 0 ? $"{noFit} do not fit the room the serving allocations leave ({TierGb(required)} required, " +
                        $"{TierGb(free)} free less a {TierGb(reserveBytes)} reserve for the step graphs and the caches' growth)" : "") +
                    (noFit > 0 && notLocked > 0 ? ", " : "") +
                    (notLocked > 0 ? $"{notLocked} past the host pinning budget or refused by the driver" : "") +
                    "; their prompt spans take the conveyor unless a span finds room to stream.");
        }
    }
}
