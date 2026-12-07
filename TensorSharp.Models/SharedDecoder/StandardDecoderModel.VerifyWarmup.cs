// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models;

public abstract partial class StandardDecoderModel
{
    private bool _warmingSpeculativeVerifier;

    internal int VerifyWarmupReuses { get; private set; }

    private void WarmConfiguredSpeculativeVerifier()
    {
        // The profile gives a representative prompt length and its K/V reservation. Both affect which capture
        // a later request can reuse. Startup work and memory are explicit because different traffic uses other plans.
        string profile = Environment.GetEnvironmentVariable("TS_SPEC_VERIFY_WARMUP");
        if (string.IsNullOrWhiteSpace(profile) || profile == "0") return;
        if (!TryParseVerifyWarmupProfile(profile, out int promptTokens, out int reserveTokens)
            || reserveTokens > MaxContextLength)
        {
            Console.Error.WriteLine($"[{Config.Architecture}] TS_SPEC_VERIFY_WARMUP expects prompt:reservation within the configured context. Skipping verify warmup.");
            return;
        }

        var options = SpeculationOptions.FromEnvironment();
        if (options.ExplicitlyDisabled || (!options.Enabled && !HasDFlash)) return;
        var speculator = SpeculatorRegistry.Create(this, options, out _);
        if (speculator is not (DraftHeadSpeculator or BlockDraftSpeculator)) return;

        WarmPooledSpeculativeVerifier(promptTokens, reserveTokens, speculator.MaxDraftTokens, speculator is DraftHeadSpeculator);
    }

    internal static bool TryParseVerifyWarmupProfile(string profile, out int promptTokens, out int reserveTokens)
    {
        promptTokens = reserveTokens = 0;
        if (string.IsNullOrWhiteSpace(profile)) return false;
        ReadOnlySpan<char> value = profile.AsSpan();
        int separator = value.IndexOf(':');
        return separator > 0
            && int.TryParse(value[..separator], NumberStyles.None, CultureInfo.InvariantCulture, out promptTokens)
            && int.TryParse(value[(separator + 1)..], NumberStyles.None, CultureInfo.InvariantCulture, out reserveTokens)
            && promptTokens > 0 && reserveTokens > promptTokens;
    }

    /// <summary>
    /// Prime the live singleton greedy verifier on a normal pooled slot. The throwaway sequence uses the same
    /// graph, cache and recurrent commit as serving. It is released before admission, and the pool's reset clears
    /// its logical state while preserving the bindings. A graph or slot evicted for memory is simply cold again.
    /// </summary>
    internal int WarmPooledSpeculativeVerifier(int promptTokens, int reserveTokens, int draftTokens, bool draftHead)
    {
        if (_holderPoolMax <= 0 || !Mesh.IsSingleDevice || !SupportsUnifiedBatching
            || GraphExecutor?.Capabilities.Replays != true || CanonicalGreedyPrefillChunk > 0)
            return 0;
        int slotWindow = BatchedSpecWindow(1);
        if (slotWindow < 2 || promptTokens < 1 || reserveTokens > MaxContextLength
            || reserveTokens <= promptTokens || draftTokens < 1)
            return 0;
        int maxWindow = Math.Min(Math.Min(slotWindow, MaxAdvancedWindowRows), 1 + Math.Min(draftTokens, SpeculationOptions.MaxAllowedDraftTokens));
        // Widths shrink by at least one per committed dummy token, so the widest step writes furthest.
        maxWindow = Math.Min(maxWindow, reserveTokens - promptTokens);
        if (maxWindow < 2) return 0;

        var target = (IBatchedSpeculativeTarget)this;
        int[] position = [promptTokens];
        SortedSet<int> widths = new(Comparer<int>.Create((left, right) => right.CompareTo(left)));
        for (int width = 2; width <= maxWindow; width++)
            widths.Add(Math.Clamp(target.SelectBatchedVerifyWindow(width, maxWindow, position), width, maxWindow));

        const string key = "\u0001warm-verify";
        string[] ids = [key];
        int safeToken = Config.VocabSize > 1 ? 1 : 0;
        var clock = Stopwatch.StartNew();
        int refusals = SlotRefusals;
        int completed = 0;
        bool pooled = false;
        bool warmup = _inWarmup;
        _inWarmup = true;
        try
        {
            int required = Math.Min(reserveTokens, (int)Math.Min(int.MaxValue, (long)promptTokens + 1 + slotWindow));
            EnsureSequenceSlot(key, reserveTokens, required);
            if (!PrefillVerifyWarmup(ids, promptTokens, safeToken)) return 0;

            var drawn = new int[maxWindow];
            var tokens = new int[maxWindow];
            Array.Fill(tokens, safeToken);
            float[] features = target.BatchedSpecVerifyKeepsDrafter ? null : new float[(long)maxWindow * SpecFeatureSize];
            using var scope = target.BeginBatchedSpeculation();
            target.BindDraftState(key);
            foreach (int width in widths)
            {
                // Draft-head serving can reserve the configured window at first use. Run widest first so no following
                // warmup width grows the snapshot allocation even on models that size it on demand.
                int reservedRows = draftHead ? maxWindow : 0;
                _warmingSpeculativeVerifier = true;
                try
                {
                    if (!target.TryBatchedSpecVerify(ids, position, width, tokens, drawn, features, reservedRows))
                        break;
                }
                finally { _warmingSpeculativeVerifier = false; }
                target.CommitBatchedSpecVerify(ids, position, [1]);
                position[0]++;
                completed++;
            }
        }
        catch (SequenceSlotUnavailableException) { }
        catch (OutOfMemoryException) { }
        catch (InvalidOperationException ex) when (IsGraphAllocationFailure(ex) || SlotRefusals > refusals) { }
        finally
        {
            try
            {
                target.ReleaseDraftState(key);
                RestorePrimaryCache();
                Slot slot = _slots?.GetValueOrDefault(key);
                OnSequenceReleased(key);
                pooled = slot != null && _slotPool?.Contains(slot) == true;
                _keptVerify = null;
            }
            finally
            {
                _inWarmup = warmup;
                ResetForwardTiming();
            }
            Console.WriteLine($"    Speculative verify warmup ({promptTokens} prompt tokens, {completed}/{widths.Count} widths, pooled={pooled}): {clock.ElapsedMilliseconds} ms");
        }
        return pooled ? completed : 0;
    }

    private bool PrefillVerifyWarmup(string[] ids, int promptTokens, int safeToken)
    {
        var scheduler = SchedulerConfig.FromEnvironment();
        int chunkLimit = Math.Max(1, scheduler.MaxNumBatchedTokens);
        if (scheduler.SoloPrefillChunkSize > 0)
            chunkLimit = Math.Min(chunkLimit, scheduler.SoloPrefillChunkSize);
        var logits = new float[1][];
        int start = 0;
        while (start < promptTokens)
        {
            int remaining = promptTokens - start;
            int preferred = PreferredSoloPrefillTokens(start, remaining);
            int count = Math.Min(remaining, !scheduler.SoloPrefillChunkSizeChosen && preferred > 0
                ? Math.Min(chunkLimit, preferred) : chunkLimit);
            var tokens = new int[count];
            Array.Fill(tokens, safeToken);
            if (!TryForwardSlots(ids, [tokens], [start], logits)) return false;
            start += count;
        }
        return true;
    }
}
