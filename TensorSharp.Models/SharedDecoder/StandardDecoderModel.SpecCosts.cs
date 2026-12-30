// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;

using TensorSharp.Cuda;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models;

/// <summary>
/// What a speculative step costs on this model, drafter and device (<see cref="SpeculationCostTable"/>): read from its
/// file at load, or measured once and written there. The unified step's drafts and windows are sized from it
/// (<see cref="SpeculationYieldPolicy"/>), so it is measured at load, on a throwaway slot, and never while requests run:
/// the choices then read a table that is the same at every launch.
/// </summary>
public abstract partial class StandardDecoderModel
{
    private SpeculationCostTable _specCosts;

    /// <summary>The measured costs of a speculative step here (null: none; the speculator's own window and gate apply).</summary>
    public SpeculationCostTable SpecCostTable => _specCosts;

    /// <summary>Tests: the costs to size speculation from, in place of a measurement.</summary>
    internal SpeculationCostTable SpecCostTableForTests { set => _specCosts = value; }

    /// <summary>Steps timed per verify width and for the plain step. The first builds the graph and, where the executor
    /// records a plan on a later run, the second records it: the median of the rest is kept.</summary>
    private const int CalibrationPasses = 5;

    /// <summary>The most draft passes timed per width (<see cref="SettledDraftMicros"/>).</summary>
    private const int CalibrationDraftPasses = 6;

    /// <summary>The rows a calibration asks the trunk's window for: every width to nine (an anchor and a per-token
    /// head's longest chain), then twelve and the widest. The trunk maps each to the window it runs
    /// (<see cref="SelectBatchedVerifyWindow"/>: its row classes where it has them); the table reads the rest off these.</summary>
    private static readonly int[] CalibrationRows = [16, 12, 9, 8, 7, 6, 5, 4, 3, 2];

    /// <summary>The counts of sequences a calibration times steps of several for, up to what the scheduler runs at once:
    /// the table reads the counts between them off these (<see cref="SpeculationCostTable.Batches"/>).</summary>
    private static readonly int[] CalibrationSequences = [2, 4, 8, 16];

    /// <summary>The rows a sequence a calibration asks the trunk's window for in a step of several, widest first, and the
    /// most rows in all such a step is timed at (wider steps are read off the slope of the widest two timed).</summary>
    private static readonly int[] CalibrationBatchRows = [16, 8, 4, 2];
    private const int CalibrationBatchRowCap = 64;

    /// <summary>Steps timed per cell of several sequences: two that build and record, and two kept (the quicker counts).</summary>
    private const int CalibrationBatchPasses = 4;

    /// <summary>
    /// Reads this model's cost table, or measures and writes it (once per model, drafter, backend, device and build).
    /// Only where speculation is configured, the cost governor measures (TS_SPEC_ADAPTIVE is not 0) and the operator set
    /// no gate of their own: elsewhere nothing reads a table.
    /// </summary>
    public override void PrepareSpeculation(SpeculationOptions options, string directory = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (Environment.GetEnvironmentVariable("TS_SPEC_ADAPTIVE") != "0")
            WithoutCountingRoutes(() => LoadOrCalibrateSpeculationCosts(options, directory ?? SpeculationCostTable.DefaultDirectory()));
    }

    /// <summary><see cref="PrepareSpeculation"/>'s table, under <paramref name="directory"/>. True when this call measured it
    /// (false: read, or none).</summary>
    internal bool LoadOrCalibrateSpeculationCosts(SpeculationOptions options, string directory)
    {
        if (_specCosts != null)
            return false;
        // (A drafter attached as its own file turns speculation on by itself: a DFlash companion, a family's assistant.)
        bool attached = HasDFlash || FamilyTokenDrafter != null || FamilyDrafter != null;
        if (options.ExplicitlyDisabled || (!options.Enabled && !attached) || options.MinDraftProb.HasValue)
            return false;
        ISpeculator speculator = SpeculatorRegistry.Create(this, options, out _);
        if (speculator == null)
            return false;
        try
        {
            // (The key holds the sequences the scheduler runs at once: the table times steps of up to that many.)
            string identity = SpeculationCostTable.IdentityFor(ModelFilePaths, Config.Architecture,
                $"{speculator.Describe()}x{speculator.ScoredDraftCapacity}", _backend.ToString(),
                $"{SpecCostDevice()}/x{CalibrationSequenceLimit}", SpecCostBuild());
            string path = SpeculationCostTable.PathFor(directory, identity);
            SpeculationCostTable table = SpeculationCostTable.TryLoad(path, identity);
            if (table != null)
            {
                _specCosts = table;
                Console.WriteLine($"    Speculation costs: read {path}: {table.Describe()}");
                return false;
            }
            var clock = Stopwatch.StartNew();
            try
            {
                table = CalibrateSpeculationCosts(speculator);
                // A host that keeps nothing for later requests keeps nothing of the timing: not the rings its sixteen lanes drafted
                // on (20 MB each for Qwen4-35B-A3B's drafter), nor the plans over them and the slots.
                if (_holderPoolMax <= 0)
                {
                    ReleaseIdleDFlashRings();
                    DropEndedGraphs();
                }
            }
            catch (Exception ex) when (ex is not (StackOverflowException or AccessViolationException))
            {
                // A load never fails for its calibration: without a table the speculator's own window and gate apply.
                Console.Error.WriteLine($"[{Config.Architecture}] speculation cost calibration failed: {ex.GetType().Name}: {ex.Message}");
                table = null;
            }
            if (table == null)
            {
                Console.WriteLine("    Speculation costs: not measured here (the speculator's own window and gate apply).");
                return false;
            }
            table.Identity = identity ?? "";
            bool saved = table.TrySave(path);
            _specCosts = table;
            Console.WriteLine($"    Speculation costs: measured in {clock.ElapsedMilliseconds} ms"
                + (saved ? $", written to {path}" : " (not written: this launch only)") + $": {table.Describe()}");
            return true;
        }
        finally
        {
            speculator.Dispose();
        }
    }

    /// <summary>The build part of a table's key: the runtime's id, those of the assemblies that hold the model's steps and the executor's
    /// kernels, and on a ggml backend the native library's. (A library built anew with another ggml release or other kernels beside the same
    /// assemblies costs differently: Mistral 5 kept verifying 8 rows on an A40 after a change of the kernels had made them 6 ms slower.)</summary>
    private string SpecCostBuild()
    {
        static string Module(object of) => of == null ? "" : "+" + of.GetType().Assembly.ManifestModule.ModuleVersionId.ToString("N")[..8];
        string native = _allocator is TensorSharp.GGML.GgmlAllocator ? TensorSharp.GGML.GgmlBasicOps.NativeLibraryId : null;
        return SpeculationCostTable.BuildId + Module(this) + Module(GraphExecutor) + (string.IsNullOrEmpty(native) ? "" : "+" + native);
    }

    /// <summary>The device part of a table's key: the processor, the devices its GPU backends were limited to, and the
    /// name of each device the model runs on (a host with different cards keeps a table for each: the same build and
    /// model on its other card costs differently). Not the host's name: a container gets a new one at every start, and
    /// would measure again beside the table it had kept on a volume.</summary>
    private string SpecCostDevice()
    {
        var context = GgmlDeviceContext;
        string devices = _allocator is CudaAllocator cuda
            ? SpecCostDeviceNames("Cuda", [cuda.DeviceId], id => CudaDevice.GetDevice(id).Name)
            : SpecCostDeviceNames(context?.BackendType.ToString(), context?.DeviceIds,
                id => TensorSharp.GGML.GgmlBasicOps.GetGpuDeviceDescription(context.BackendType, id));
        return SpecCostDevice(SpecCostProcessor(), Environment.GetEnvironmentVariable, devices);
    }

    /// <summary><see cref="SpecCostDevice()"/> of its parts: all that a key knows of the host.</summary>
    internal static string SpecCostDevice(string processor, Func<string, string> variable, string devices)
    {
        string device = processor;
        foreach (string name in new[] { "CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES" })
            if (variable(name) is { Length: > 0 } visible)
                device += $"/{name}={visible}";
        return device + devices;
    }

    /// <summary>The processor: its architecture, its name where the system gives one, and the threads this process may use.</summary>
    internal static string SpecCostProcessor()
    {
        string name = null;
        try
        {
            if (OperatingSystem.IsLinux()) name = ProcessorInCpuInfo(File.ReadLines("/proc/cpuinfo"));
            else if (OperatingSystem.IsWindows()) name = Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER");
            else name = CpuWorkerPool.MacProcessorName();
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        return $"{RuntimeInformation.ProcessArchitecture}{(string.IsNullOrWhiteSpace(name) ? "" : "=" + name.Trim())} x{Environment.ProcessorCount}";
    }

    /// <summary>The processor in the lines of /proc/cpuinfo: its model name, or where the kernel gives none (ARM64) the
    /// implementer and part number of each kind of core. Empty where it gives neither.</summary>
    internal static string ProcessorInCpuInfo(IEnumerable<string> lines)
    {
        string implementer = "";
        var cores = new SortedSet<string>(StringComparer.Ordinal);
        foreach (string line in lines)
        {
            int colon = line.IndexOf(':');
            if (colon < 0) continue;
            string value = line[(colon + 1)..].Trim();
            switch (line[..colon].Trim())
            {
                case "model name": return value;
                case "CPU implementer": implementer = value; break;
                case "CPU part": cores.Add($"{implementer}/{value}"); break;
            }
        }
        return string.Join('+', cores);
    }

    /// <summary>"/backend:index=name" for each device (the index alone where the backend gives no name); empty without devices.</summary>
    internal static string SpecCostDeviceNames(string backend, int[] deviceIds, Func<int, string> describe)
    {
        if (deviceIds == null || deviceIds.Length == 0)
            return "";
        var names = new System.Text.StringBuilder();
        foreach (int id in deviceIds)
        {
            string name = null;
            try { name = describe(id); }
            catch (Exception ex) when (ex is not (StackOverflowException or AccessViolationException)) { }
            names.Append('/').Append(backend).Append(':').Append(id);
            if (!string.IsNullOrWhiteSpace(name)) names.Append('=').Append(name.Trim());
        }
        return names.ToString();
    }

    /// <summary>The most sequences a calibration times a step of: what the scheduler runs at once, within the counts it times.</summary>
    private static int CalibrationSequenceLimit
        => Math.Clamp(SchedulerConfig.FromEnvironment().MaxNumRunningSequences, 1, CalibrationSequences[^1]);

    /// <summary>
    /// Times plain decode steps, verify steps of every window the trunk takes and draft passes of every width the drafter
    /// is asked for, on a throwaway slot over a short dummy prompt (the graphs, caches and commits a request's
    /// steps use). A width that finds no memory for its buffers is marked as one the device cannot verify. Null where
    /// the unified verify does not run here (several devices, an executor that does not replay plans).
    /// </summary>
    internal SpeculationCostTable CalibrateSpeculationCosts(ISpeculator speculator, int promptTokens = 24)
    {
        if (!Mesh.IsSingleDevice || !SupportsUnifiedBatching
            || GraphExecutor?.Capabilities.Replays != true || CanonicalGreedyPrefillChunk > 0)
            return null;
        int slotWindow = Math.Min(BatchedSpecWindow(1), SpeculationCostTable.MaxRows);
        if (slotWindow < 2)
            return null;
        var target = (IBatchedSpeculativeTarget)this;
        int[] position = [promptTokens];
        // The windows the trunk runs for those rows, widest first (a wider window never grows what a narrower one sized).
        var widths = new SortedSet<int>(Comparer<int>.Create((left, right) => right.CompareTo(left)));
        foreach (int rows in CalibrationRows)
            if (rows <= slotWindow)
                widths.Add(Math.Clamp(target.SelectBatchedVerifyWindow(rows, slotWindow, position), rows, slotWindow));
        widths.Add(slotWindow);
        widths.Add(1);
        // A copy's wider windows after every other (one that finds no room must not cost the table the rest): the widest, and one
        // half as wide, the table reading the widths between off these.
        int copyWindow = Math.Min(target.BatchedCopyWindow(1), SpeculationCostTable.MaxRows);
        var timed = new List<int>(widths);
        if (copyWindow / 2 > slotWindow) timed.Add(copyWindow / 2);
        if (copyWindow > slotWindow) timed.Add(copyWindow);
        int draftCap = Math.Max(1, Math.Min(speculator.ScoredDraftCapacity, slotWindow - 1));
        int reserve = promptTokens + (timed.Count + 1) * CalibrationPasses + 2 * Math.Max(slotWindow, copyWindow) + draftCap + 8;
        if (reserve > MaxContextLength)
            return null;
        // The steps of several sequences advance every slot a row a pass: their plain step and each of their windows.
        int batchReserve = reserve + CalibrationSequences.Length * (CalibrationBatchRows.Length + 2) * CalibrationBatchPasses;
        int sequenceLimit = batchReserve <= MaxContextLength ? CalibrationSequenceLimit : 1;
        if (sequenceLimit > 1) reserve = batchReserve;
        var batchKeys = new List<string>();

        var table = new SpeculationCostTable { DraftsPerToken = speculator.DraftsPerToken };
        const string key = "\u0001spec-costs";
        string[] ids = [key];
        int safeToken = Config.VocabSize > 1 ? 1 : 0;
        bool warmup = _inWarmup;
        _inWarmup = true;
        bool measured = false;
        try
        {
            EnsureSequenceSlot(key, reserve, reserve);
            if (!PrefillVerifyWarmup(ids, promptTokens, safeToken)) return null;
            table.PlainMicros = TimePlainSteps(ids, position, safeToken, CalibrationPasses);

            var drawn = new int[Math.Max(slotWindow, copyWindow)];
            // Rows of different tokens: a window of one repeated token would route every row to the same experts and
            // cost less than a request's window does.
            var tokens = new int[drawn.Length];
            for (int i = 0; i < tokens.Length; i++)
                tokens[i] = (int)((1 + (long)i * 7919) % Math.Max(1, Config.VocabSize));
            float[] features = target.BatchedSpecVerifyKeepsDrafter ? null : new float[(long)drawn.Length * SpecFeatureSize];
            // (A per-token head's serving reserves its window at first use: the same here, so no width grows it.)
            int reservedRows = speculator is DraftHeadSpeculator ? slotWindow : 0;
            using var scope = target.BeginBatchedSpeculation();
            target.BindDraftState(key);
            var samples = new List<long>(CalibrationPasses);
            foreach (int width in timed)
            {
                samples.Clear();
                bool ran = true;
                for (int pass = 0; pass < CalibrationPasses && ran; pass++)
                {
                    long t0 = Stopwatch.GetTimestamp();
                    try
                    {
                        ran = target.TryBatchedSpecVerify(ids, position, width, tokens, drawn, features, reservedRows);
                        if (ran) target.CommitBatchedSpecVerify(ids, position, [1]);
                    }
                    catch (Exception ex) when (ex is OutOfMemoryException || (ex is InvalidOperationException && IsGraphAllocationFailure(ex)))
                    {
                        ran = false;
                    }
                    if (!ran) break;
                    position[0]++;
                    if (pass > 1) samples.Add(Stopwatch.GetTimestamp() - t0);
                }
                if (!ran || samples.Count == 0)
                {
                    // No room for this width's buffers: the device does not verify it.
                    table.StepMicros[width] = SpeculationCostTable.Unavailable;
                    if (!_slots.TryGetValue(key, out Slot slot) || slot.Length != position[0])
                        break;   // the failed verify left the slot past its committed rows: no further timing on it
                    continue;
                }
                samples.Sort();
                table.StepMicros[width] = Math.Max(1, samples[samples.Count / 2] * 1_000_000 / Stopwatch.Frequency);
                measured = true;
            }
            if (measured && table.StepMicros[1] > 0)
            {
                TimeDraftPasses(speculator, table, key, position[0], draftCap, safeToken);
                if (sequenceLimit > 1)
                    TimeBatchedSteps(speculator, table, key, position[0], promptTokens, reserve, slotWindow, draftCap, safeToken,
                        sequenceLimit, batchKeys);
            }
        }
        catch (SequenceSlotUnavailableException) { }
        catch (SequenceRoomExhaustedException) { }   // no room for the timing's own slot: the load goes on without it
        catch (OutOfMemoryException) { }
        catch (InvalidOperationException ex) when (IsGraphAllocationFailure(ex)) { }
        finally
        {
            try
            {
                target.ReleaseDraftState(key);
                RestorePrimaryCache();
                OnSequenceReleased(key);
                foreach (string other in batchKeys)
                {
                    target.ReleaseDraftState(other);
                    OnSequenceReleased(other);
                }
                _keptVerify = null;
            }
            finally
            {
                _inWarmup = warmup;
                ResetForwardTiming();
            }
        }
        return measured && table.StepMicros[1] > 0 ? table : null;
    }

    /// <summary>Plain decode steps on the calibration slot (one token a step, as a request that does not speculate
    /// decodes): the price a parked request pays, and the one drafting is judged against.</summary>
    private long TimePlainSteps(string[] ids, int[] position, int safeToken, int passes)
    {
        int n = ids.Length;
        var samples = new List<long>(passes);
        var logits = new float[n][];
        var next = new int[n];
        // Several sequences decode different tokens: one token for all of them would route every sequence to the same
        // experts, and their step would read cheaper than requests' steps are.
        var tokens = new int[n][];
        for (int i = 0; i < n; i++)
            tokens[i] = [n == 1 ? safeToken : (int)((1 + (long)i * 7919) % Math.Max(1, Config.VocabSize))];
        bool greedy = SupportsUnifiedGreedyIds;
        for (int pass = 0; pass < passes; pass++)
        {
            long t0 = Stopwatch.GetTimestamp();
            bool ran = greedy ? TryForwardUnifiedGreedy(ids, tokens, (int[])position.Clone(), next)
                : TryForwardSlots(ids, tokens, (int[])position.Clone(), logits);
            if (!ran) return 0;
            for (int i = 0; i < n; i++) position[i]++;
            if (pass > 1) samples.Add(Stopwatch.GetTimestamp() - t0);
        }
        return Micros(samples);
    }

    /// <summary>The kept samples' middle one (the quicker of two), in whole microseconds.</summary>
    private static long Micros(List<long> samples)
    {
        if (samples.Count == 0) return 0;
        samples.Sort();
        return Math.Max(1, samples[(samples.Count - 1) / 2] * 1_000_000 / Stopwatch.Frequency);
    }

    /// <summary>
    /// The steps of several sequences (<see cref="SpeculationCostTable.Batches"/>), for each count of
    /// <see cref="CalibrationSequences"/> up to <paramref name="sequenceLimit"/>: their plain decode step, their verify
    /// of each window of <see cref="CalibrationBatchRows"/> within <see cref="CalibrationBatchRowCap"/> rows in all, and
    /// one draft pass for all of them where the drafter makes one. On throwaway slots beside the first
    /// (<paramref name="keys"/>: the caller releases them). A count whose slots or buffers find no memory ends the
    /// timing; the counts timed before it stay.
    /// </summary>
    private void TimeBatchedSteps(ISpeculator speculator, SpeculationCostTable table, string firstKey, int firstPosition,
        int promptTokens, int reserve, int slotWindow, int draftCap, int safeToken, int sequenceLimit, List<string> keys)
    {
        var target = (IBatchedSpeculativeTarget)this;
        var ids = new List<string> { firstKey };
        var at = new List<int> { firstPosition };
        var samples = new List<long>(CalibrationBatchPasses);
        try
        {
            foreach (int sequences in CalibrationSequences)
            {
                if (sequences > sequenceLimit)
                    break;
                while (ids.Count < sequences)
                {
                    string key = $"{firstKey}-{ids.Count}";
                    EnsureSequenceSlot(key, reserve, reserve);
                    keys.Add(key);
                    if (!PrefillVerifyWarmup([key], promptTokens, safeToken)) return;
                    target.BindDraftState(key);
                    ids.Add(key);
                    at.Add(promptTokens);
                }
                string[] lanes = ids.ToArray();
                int[] position = at.ToArray();
                var batch = new SpeculationCostTable.Batch(sequences);
                batch.PlainMicros = TimePlainSteps(lanes, position, safeToken, CalibrationBatchPasses);
                foreach (string id in lanes) target.BindDraftState(id);

                var widths = new List<int>();
                foreach (int rows in CalibrationBatchRows)
                {
                    if (rows > slotWindow) continue;
                    int width = Math.Clamp(target.SelectBatchedVerifyWindow(rows, slotWindow, position), rows, slotWindow);
                    if (sequences * width <= CalibrationBatchRowCap && !widths.Contains(width)) widths.Add(width);
                }
                widths.Add(1);
                bool intact = true;
                foreach (int width in widths)
                {
                    var tokens = new int[sequences * width];
                    for (int i = 0; i < tokens.Length; i++)
                        tokens[i] = (int)((1 + (long)i * 7919) % Math.Max(1, Config.VocabSize));
                    var drawn = new int[tokens.Length];
                    float[] features = target.BatchedSpecVerifyKeepsDrafter ? null : new float[(long)tokens.Length * SpecFeatureSize];
                    var kept = new int[sequences];
                    Array.Fill(kept, 1);
                    samples.Clear();
                    bool ran = true;
                    for (int pass = 0; pass < CalibrationBatchPasses && ran; pass++)
                    {
                        long t0 = Stopwatch.GetTimestamp();
                        try
                        {
                            ran = target.TryBatchedSpecVerify(lanes, position, width, tokens, drawn, features, 0);
                            if (ran) target.CommitBatchedSpecVerify(lanes, position, kept);
                        }
                        catch (Exception ex) when (ex is OutOfMemoryException || (ex is InvalidOperationException && IsGraphAllocationFailure(ex)))
                        {
                            ran = false;
                        }
                        if (!ran) break;
                        for (int i = 0; i < sequences; i++) position[i]++;
                        if (pass > 1) samples.Add(Stopwatch.GetTimestamp() - t0);
                    }
                    if (ran && samples.Count > 0)
                    {
                        batch.StepMicros[width] = Micros(samples);
                        continue;
                    }
                    // No room for this many rows: the device does not verify them (nor wider windows of this many sequences).
                    batch.StepMicros[width] = SpeculationCostTable.Unavailable;
                    for (int i = 0; i < sequences && intact; i++)
                        intact = _slots.TryGetValue(lanes[i], out Slot slot) && slot.Length == position[i];
                    if (!intact) break;
                }
                if (intact && batch.StepMicros[1] > 0)
                    TimeBatchedDraftPasses(speculator, batch, lanes, position, draftCap, safeToken);
                if (batch.StepMicros[1] > 0)
                    table.Batches.Add(batch);
                if (!intact)
                    return;   // a failed verify left a slot past its committed rows: no further timing on these slots
                at = new List<int>(position);
            }
        }
        catch (SequenceSlotUnavailableException) { }
        catch (SequenceRoomExhaustedException) { }   // no room for the timing's own slot: the load goes on without it
        catch (OutOfMemoryException) { }
        catch (InvalidOperationException ex) when (IsGraphAllocationFailure(ex)) { }
    }

    /// <summary>One draft pass for every sequence of a step (the block drafter's batched pass, the per-token heads'
    /// chained one), as the unified step runs it: its time by the tokens each sequence was asked for. A drafter that
    /// does not draft for several at once leaves none (each sequence then pays its own pass).</summary>
    private void TimeBatchedDraftPasses(ISpeculator speculator, SpeculationCostTable.Batch batch, string[] lanes, int[] position,
        int draftCap, int safeToken)
    {
        if (!speculator.NeedsHiddenState)
            return;
        var target = (IBatchedSpeculativeTarget)this;
        int n = lanes.Length;
        try
        {
            var anchors = new int[n];
            Array.Fill(anchors, safeToken);
            if (speculator is BlockDraftSpeculator && target.BatchDraftBlockWidth > 0)
            {
                int width = target.BatchDraftTakesNarrowBlocks ? Math.Min(target.BatchDraftBlockWidth, draftCap) : target.BatchDraftBlockWidth;
                var carries = new float[n][];
                var tokens = new int[n][];
                var confidences = new float[n][];
                for (int i = 0; i < n; i++)
                {
                    carries[i] = new float[SpecFeatureSize];
                    tokens[i] = new int[width];
                    confidences[i] = new float[width];
                }
                batch.DraftMicros[Math.Min(width, SpeculationCostTable.MaxRows)] = SettledDraftMicros(() =>
                {
                    foreach (string id in lanes)
                    {
                        target.BindDraftState(id);
                        NoteDraftText([safeToken]);   // the head's rows an ordinary text's drafts score
                    }
                    long t0 = Stopwatch.GetTimestamp();
                    return target.TryDraftBatch(lanes, anchors, carries, (int[])position.Clone(), tokens, confidences)
                        ? Stopwatch.GetTimestamp() - t0 : 0;
                });
            }
            else if (speculator is DraftHeadSpeculator head && target.SupportsBatchedDraftChain)
            {
                var tokens = new int[n][];
                var rows = new float[n][];
                var starts = new int[n];
                var caps = new int[n];
                var gates = new float[n];
                var ids = new int[n][];
                var probabilities = new float[n][];
                var steps = new int[n];
                var carry = new float[SpecFeatureSize];
                // (Every chain runs to its cap: no gate stops it. The table reads fewer tokens off the per-token cost.)
                batch.DraftMicros[Math.Min(draftCap, SpeculationCostTable.MaxRows)] = SettledDraftMicros(() =>
                {
                    for (int i = 0; i < n; i++)
                    {
                        target.BindDraftState(lanes[i]);
                        if (!target.CanBatchDraftChain(lanes[i])) return 0;
                        head.PrepareChain(safeToken, position[i], carry, out tokens[i], out rows[i], out starts[i]);
                        caps[i] = draftCap;
                        ids[i] = new int[draftCap];
                        probabilities[i] = new float[draftCap];
                    }
                    long t0 = Stopwatch.GetTimestamp();
                    return target.TryDraftChainBatch(lanes, tokens, rows, starts, caps, gates, ids, probabilities, steps)
                        ? Stopwatch.GetTimestamp() - t0 : 0;
                });
            }
        }
        catch (Exception ex) when (ex is not (StackOverflowException or AccessViolationException))
        {
            Console.Error.WriteLine($"[{Config.Architecture}] speculation cost calibration: draft passes of {n} sequences not timed ({ex.GetType().Name}: {ex.Message})");
            Array.Clear(batch.DraftMicros);
        }
    }

    /// <summary>
    /// Microseconds of a draft pass as a request's passes run: past the run that builds its graph and the one that records it
    /// (ggml-cuda captures a graph on its second call and replays it from the third), the quickest one once two agree within
    /// 2%, <see cref="CalibrationDraftPasses"/> runs at most. A pass is short beside a step, so one bad sample is most of its
    /// price: the slower of the second and third runs read Qwen4's DFlash2 at 7.8 ms on an A40, where requests' passes take
    /// 2.6, and the governor, charging every step the difference, parked the drafter on prose it was gaining on.
    /// </summary>
    /// <param name="run">Runs the pass once and returns its ticks; 0 when it did not run (nothing is priced then).</param>
    internal static long SettledDraftMicros(Func<long> run)
    {
        const int Unsettled = 2;
        long best = 0, next = 0;   // the two quickest
        for (int pass = 0; pass < CalibrationDraftPasses && (next == 0 || next > best + best / 50); pass++)
        {
            long ticks = run();
            if (ticks <= 0) return 0;
            if (pass < Unsettled) continue;
            if (best == 0 || ticks < best) (best, next) = (ticks, best);
            else if (next == 0 || ticks < next) next = ticks;
        }
        return Math.Max(1, best * 1_000_000 / Stopwatch.Frequency);
    }

    /// <summary>The drafter's passes on the calibration slot: each width it can be asked for (its whole block alone where
    /// a pass makes the block at once), through the speculator itself. A drafter that cannot run here leaves no draft
    /// times, and the policy prices its passes by a share of a step.</summary>
    private void TimeDraftPasses(ISpeculator speculator, SpeculationCostTable table, string key, int position, int draftCap, int safeToken)
    {
        if (!speculator.NeedsHiddenState)
            return;   // a lookup: no pass to time
        try
        {
            var carry = new float[SpecFeatureSize];
            var drafts = new List<int>(draftCap);
            var confidences = new List<float>(draftCap);
            bool everyWidth = speculator.DraftsPerToken || (speculator is BlockDraftSpeculator block && block.DraftsToWindow);
            // (The slot's drafter state is what the verifies above left: the rows a request's drafter reads.)
            for (int k = draftCap; k >= 1; k = everyWidth ? k - 1 : 0)
            {
                table.DraftMicros[k] = SettledDraftMicros(() =>
                {
                    drafts.Clear();
                    confidences.Clear();
                    // (A verify's commit leaves the primary cache bound: the pass runs on the calibration slot.)
                    ((IBatchedSpeculativeTarget)this).BindDraftState(key);
                    NoteDraftText([safeToken]);
                    long t0 = Stopwatch.GetTimestamp();
                    speculator.ProposeScored(new DraftContext { LastToken = safeToken, Position = position, MaxTokens = k, CarryHidden = carry },
                        drafts, confidences);
                    return Stopwatch.GetTimestamp() - t0;
                });
            }
        }
        catch (Exception ex) when (ex is not (StackOverflowException or AccessViolationException))
        {
            // The drafter could not run on this slot: its passes are priced by a share of a step instead.
            Console.Error.WriteLine($"[{Config.Architecture}] speculation cost calibration: draft passes not timed ({ex.GetType().Name}: {ex.Message})");
            Array.Clear(table.DraftMicros);
        }
    }
}
