// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;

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

    /// <summary>Draft passes timed per width (the first is dropped).</summary>
    private const int CalibrationDraftPasses = 3;

    /// <summary>The rows a calibration asks the trunk's window for: every width to nine (an anchor and a per-token
    /// head's longest chain), then twelve and the widest. The trunk maps each to the window it runs
    /// (<see cref="SelectBatchedVerifyWindow"/>: its row classes where it has them); the table reads the rest off these.</summary>
    private static readonly int[] CalibrationRows = [16, 12, 9, 8, 7, 6, 5, 4, 3, 2];

    /// <summary>
    /// Reads this model's cost table, or measures and writes it (once per model, drafter, backend, device and build).
    /// Only where speculation is configured, the cost governor measures (TS_SPEC_ADAPTIVE is not 0) and the operator set
    /// no gate of their own: elsewhere nothing reads a table.
    /// </summary>
    private void LoadOrCalibrateSpeculationCosts()
    {
        if (Environment.GetEnvironmentVariable("TS_SPEC_ADAPTIVE") == "0")
            return;
        LoadOrCalibrateSpeculationCosts(SpeculationOptions.FromEnvironment(), SpeculationCostTable.DefaultDirectory());
    }

    /// <summary><see cref="LoadOrCalibrateSpeculationCosts()"/> for these options, with the tables under
    /// <paramref name="directory"/>. True when the table was measured by this call (false: read, or none).</summary>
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
            string identity = SpeculationCostTable.IdentityFor(ModelFilePaths, Config.Architecture,
                $"{speculator.Describe()}x{speculator.ScoredDraftCapacity}", _backend.ToString(), SpecCostDevice(),
                SpeculationCostTable.BuildId);
            string path = SpeculationCostTable.PathFor(directory, identity);
            SpeculationCostTable table = SpeculationCostTable.TryLoad(path, identity);
            if (table != null)
            {
                _specCosts = table;
                Console.WriteLine($"    Speculation costs: read {path}: {table.Describe()}");
                return false;
            }
            var clock = Stopwatch.StartNew();
            try { table = CalibrateSpeculationCosts(speculator); }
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

    /// <summary>The device part of a table's key: the machine, and the devices its GPU backends were limited to.</summary>
    private static string SpecCostDevice()
    {
        string device = Environment.MachineName;
        foreach (string name in new[] { "CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES" })
            if (Environment.GetEnvironmentVariable(name) is { Length: > 0 } visible)
                device += $"/{name}={visible}";
        return device;
    }

    /// <summary>
    /// Times plain decode steps, verify steps of every window the trunk takes and draft passes of every width the drafter
    /// is asked for, on a pooled throwaway slot over a short dummy prompt (the graphs, caches and commits a request's
    /// steps use). A width that finds no memory for its buffers is marked as one the device cannot verify. Null where
    /// the unified verify does not run here (several devices, an executor that does not replay plans).
    /// </summary>
    internal SpeculationCostTable CalibrateSpeculationCosts(ISpeculator speculator, int promptTokens = 24)
    {
        if (_holderPoolMax <= 0 || !Mesh.IsSingleDevice || !SupportsUnifiedBatching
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
        int draftCap = Math.Max(1, Math.Min(speculator.ScoredDraftCapacity, slotWindow - 1));
        int reserve = promptTokens + (widths.Count + 1) * CalibrationPasses + 2 * slotWindow + draftCap + 8;
        if (reserve > MaxContextLength)
            return null;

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
            TimePlainSteps(table, ids, position, safeToken);

            var drawn = new int[slotWindow];
            // Rows of different tokens: a window of one repeated token would route every row to the same experts and
            // cost less than a request's window does.
            var tokens = new int[slotWindow];
            for (int i = 0; i < tokens.Length; i++)
                tokens[i] = (int)((1 + (long)i * 7919) % Math.Max(1, Config.VocabSize));
            float[] features = target.BatchedSpecVerifyKeepsDrafter ? null : new float[(long)slotWindow * SpecFeatureSize];
            // (A per-token head's serving reserves its window at first use: the same here, so no width grows it.)
            int reservedRows = speculator is DraftHeadSpeculator ? slotWindow : 0;
            using var scope = target.BeginBatchedSpeculation();
            target.BindDraftState(key);
            var samples = new List<long>(CalibrationPasses);
            foreach (int width in widths)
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
                TimeDraftPasses(speculator, table, key, position[0], draftCap, safeToken);
        }
        catch (SequenceSlotUnavailableException) { }
        catch (OutOfMemoryException) { }
        catch (InvalidOperationException ex) when (IsGraphAllocationFailure(ex)) { }
        finally
        {
            try
            {
                target.ReleaseDraftState(key);
                RestorePrimaryCache();
                OnSequenceReleased(key);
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
    private void TimePlainSteps(SpeculationCostTable table, string[] ids, int[] position, int safeToken)
    {
        var samples = new List<long>(CalibrationPasses);
        var logits = new float[1][];
        var next = new int[1];
        bool greedy = SupportsUnifiedGreedyIds;
        for (int pass = 0; pass < CalibrationPasses; pass++)
        {
            long t0 = Stopwatch.GetTimestamp();
            bool ran = greedy ? TryForwardUnifiedGreedy(ids, [[safeToken]], [position[0]], next)
                : TryForwardSlots(ids, [[safeToken]], [position[0]], logits);
            if (!ran) return;
            position[0]++;
            if (pass > 1) samples.Add(Stopwatch.GetTimestamp() - t0);
        }
        samples.Sort();
        table.PlainMicros = Math.Max(1, samples[samples.Count / 2] * 1_000_000 / Stopwatch.Frequency);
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
            var samples = new List<long>(CalibrationDraftPasses);
            // (The slot's drafter state is what the verifies above left: the rows a request's drafter reads.)
            for (int k = draftCap; k >= 1; k = everyWidth ? k - 1 : 0)
            {
                samples.Clear();
                for (int pass = 0; pass < CalibrationDraftPasses; pass++)
                {
                    drafts.Clear();
                    confidences.Clear();
                    // (A verify's commit leaves the primary cache bound: the pass runs on the calibration slot.)
                    ((IBatchedSpeculativeTarget)this).BindDraftState(key);
                    long t0 = Stopwatch.GetTimestamp();
                    speculator.ProposeScored(new DraftContext { LastToken = safeToken, Position = position, MaxTokens = k, CarryHidden = carry },
                        drafts, confidences);
                    if (pass > 0) samples.Add(Stopwatch.GetTimestamp() - t0);
                }
                samples.Sort();
                table.DraftMicros[k] = Math.Max(1, samples[samples.Count / 2] * 1_000_000 / Stopwatch.Frequency);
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
