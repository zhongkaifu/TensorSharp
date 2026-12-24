// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Threading;

namespace TensorSharp.Models
{
    /// <summary>
    /// Row replay: a family's bounded replay of a prompt call (DeepSeek V4.1's YOCO, docs/design/deepseek-unified.md G9). From
    /// the family's replay layer on, the steps of a forward call (a model forward's tokens; a request's chunk of a slot step,
    /// <see cref="BeginSlotReplayCalls"/>) compute only the rows of the call's last
    /// <see cref="RowReplayPolicy.Keep"/> positions; the replay layer's attention input (<see cref="EmitAttentionInput"/>,
    /// where a family writes the caches later layers read) still runs over every row, then the step's rows are cut
    /// (<see cref="GraphStep.PruneToTailRows"/>) and the stream with them. The replay layers' caches hold no rows for the skipped
    /// positions, so their attention must not read them (the family masks positions before
    /// <see cref="GraphStep.ReplayStartOf"/>), and a rewind whose next row's window would reach one is refused (the caller
    /// prefills again). Approximate by design: a family opts in with its own default and knob.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>A family's row replay: from <paramref name="Layer"/> on, a call's steps compute its last
        /// <paramref name="Keep"/> positions' rows only (<see cref="Active"/> when both are set).</summary>
        protected readonly record struct RowReplayPolicy(int Layer, int Keep)
        {
            public bool Active => Layer >= 0 && Keep > 0;
        }

        /// <summary>
        /// The family's row replay (see the file's summary), or none (the default). Steps it never cuts: a verify window or any
        /// step reading every row's logits, media rows, a position table, captures at or past the replay layer, the draft and
        /// DFlash follows, one-row sequences, and steps of a call whose replay starts at or before its first position (a call
        /// no longer than <see cref="RowReplayPolicy.Keep"/>).
        /// </summary>
        protected virtual RowReplayPolicy RowReplay => default;

        /// <summary>The family's per-row values a step made before its replay cut, cut to the kept rows
        /// (<see cref="GraphStep.KeptRowsOf"/>; called right after <see cref="GraphStep.PruneToTailRows"/>). Default: nothing.</summary>
        protected virtual void CutReplayRows(GraphStep step) { }

        // ---------------------------------------------------------------- calls

        /// <summary>The active sequence's call a row replay measures from: [start, end) positions, -1 outside a forward call.</summary>
        private int _replayCallStart = -1, _replayCallEnd = -1;

        /// <summary>The active sequence's spans [begin, end) whose rows the replay layers did not compute (see
        /// <see cref="Slot.ReplaySkipped"/>).</summary>
        private List<(int Begin, int End)> _replaySkipped = new();

        /// <summary>A forward of <paramref name="tokens"/> rows from the active length opens a call (an outer call stays the
        /// call: a refill's last token runs inside it); true when this one opened it. A call that carries media rows replays
        /// nothing (its bounds end where it starts): its media steps run every layer over every row, and their sliding windows
        /// would read replay-layer rows that a cut step of the same call before them never wrote (the legacy V4.1 engine turned
        /// YOCO off for a visual call alike).</summary>
        private bool BeginReplayCall(int tokens)
        {
            if (!RowReplay.Active || _replayCallStart >= 0) return false;
            _replayCallStart = _cacheSeqLen;
            _replayCallEnd = _pendingMedia.Count > 0 ? _cacheSeqLen : checked(_cacheSeqLen + tokens);
            return true;
        }

        private void EndReplayCall(bool opened)
        {
            if (!opened) return;
            _replayCallStart = _replayCallEnd = -1;
        }

        /// <summary>
        /// The slot engine's calls (<see cref="TryForwardSlots"/>, the unified step): each request's chunk of more than one row
        /// is a call over its rows, as a model forward's tokens are (the engine forwards a prompt in the chunks it schedules,
        /// as it called the legacy engines), opened on the request's slot unless an outer call holds it (a step split into
        /// ring rounds or halves stays one call). Returns the slots it opened, for <see cref="EndSlotReplayCalls"/>; null
        /// without a row replay policy.
        /// </summary>
        private Slot[] BeginSlotReplayCalls(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> chunks, int[] starts)
        {
            if (!RowReplay.Active || _slots == null || requestIds == null) return null;
            // The bound request's slot object is written back first: the step reads the slots, not the active fields.
            RestorePrimaryCache();
            Slot[] opened = null;
            for (int s = 0; s < requestIds.Count; s++)
            {
                if (chunks[s] is not { Length: > 1 } chunk || requestIds[s] == null || !_slots.TryGetValue(requestIds[s], out Slot slot)
                    || slot.ReplayCallStart >= 0 || slot.Length != starts[s])
                    continue;
                slot.ReplayCallStart = starts[s];
                slot.ReplayCallEnd = checked(starts[s] + chunk.Length);
                (opened ??= new Slot[requestIds.Count])[s] = slot;
            }
            return opened;
        }

        private static void EndSlotReplayCalls(Slot[] opened)
        {
            if (opened == null) return;
            foreach (Slot slot in opened)
                if (slot != null) slot.ReplayCallStart = slot.ReplayCallEnd = -1;
        }

        // ---------------------------------------------------------------- steps

        private static int s_replayPlacementNoted;

        /// <summary>
        /// The row replay of this step (<see cref="GraphStep.ReplayStarts"/>, <see cref="GraphStep.ReplayKeep"/>): per sequence
        /// whose call replays, the call's replay start and the rows the step keeps from the replay layer on (at least one: a
        /// step wholly before the replay start keeps its last row, whose replay-layer values nothing reads, so that the step
        /// still ends in the head). Records the positions the replay layers skip on the slot. A stage of a layer split takes the
        /// plan its step runs under (<see cref="_stageReplay"/>).
        /// </summary>
        private void PlanRowReplay(GraphStep step, GraphRequest request, int from, int to, bool head)
        {
            if (!RowReplay.Active || step.RowsPruned || step.ReplayStarts != null) return;
            if (_stageReplay is { } staged)
            {
                step.ReplayStarts = staged.Starts;
                step.ReplayKeep = staged.Keep;
                return;
            }
            if (PlanCallReplay(step.Slots, step.Counts, step.Starts, request, step.VisionRows != null || step.InjectedRows != null
                    || step.BlockRows || step.PositionTable >= 0, step.IsDecode) is not { } plan)
                return;
            if (from != 0 || to != Config.NumLayers || !head)
            {
                // A step that ends before the head (a pipeline stage outside the staged runner) hands every row on.
                NoteRowReplayOff($"steps over layers {from}..{to - 1} alone");
                return;
            }
            (step.ReplayStarts, step.ReplayKeep) = plan;
        }

        /// <summary>The replay plan of a layer split's step (<see cref="PlanCallReplay"/>), made once for all its stages.</summary>
        private (int[] Starts, int[] Keep)? PlanStagedRowReplay(Slot[] slots, int[] counts, int[] starts, GraphRequest request, bool media)
            => RowReplay.Active ? PlanCallReplay(slots, counts, starts, request, media, decode: false) : null;

        /// <summary>The plan of a layer split's stage: the replay starts, and the rows kept where the stage holds the replay layer
        /// (null on an earlier stage, which runs every row, and on a later one, whose rows are the kept ones already).</summary>
        private (int[] Starts, int[] Keep)? _stageReplay;

        /// <summary>
        /// Per sequence of a step over <paramref name="slots"/> whose call replays: the call's replay start (-1: none) and the rows
        /// kept from the replay layer on; null when none replays (or the request reads rows the replay would cut).
        /// </summary>
        private (int[] Starts, int[] Keep)? PlanCallReplay(Slot[] slots, int[] counts, int[] stepStarts, GraphRequest request, bool media, bool decode)
        {
            RowReplayPolicy replay = RowReplay;
            // A block drafter whose rows all come from layers after the replay layer reads the kept rows there (its follow writes
            // them, a capture of the last row takes it): the replay keeps at least the window + 8 positions of a call, more than
            // the drafter's window reads before the next anchor. A capture of every row, or of a layer at or before the replay
            // layer, reads rows the replay cuts.
            // (A node of a multi-node pipeline without the drafter takes its targets as the nodes agreed them: every node plans alike.)
            bool drafterAfterReplay = (DFlashSettings?.TargetLayerIds ?? _nodeDraftTargets) is { } targets
                && Array.TrueForAll(targets, t => t > replay.Layer);
            if (request.AllRowLogits || request.CaptureFinal || request.FollowDraft != DraftFollow.None
                || (request.FollowDFlash != null && !drafterAfterReplay) || media || request.PositionTable != null
                || Array.Exists(request.CaptureLayers, c => c >= replay.Layer && !(drafterAfterReplay && c > replay.Layer && request.CaptureTail == 1)))
                return null;
            int[] starts = null, keep = null;
            for (int s = 0; s < slots.Length; s++)
            {
                Slot slot = slots[s];
                int count = counts[s], start = stepStarts[s], replayStart = slot.ReplayCallEnd - replay.Keep;
                // Rows outside any call (no path forwards a prompt so today: model forwards and the slot engine's steps open
                // one) run exact prefill, said once.
                if (slot.ReplayCallStart < 0 && count > replay.Keep) NoteRowReplayOff("rows forwarded outside a call");
                if (count <= 1 || slot.ReplayCallStart < 0 || replayStart <= slot.ReplayCallStart
                    || start < slot.ReplayCallStart || start + count > slot.ReplayCallEnd)
                    continue;
                if (starts == null)
                {
                    starts = new int[slots.Length];
                    Array.Fill(starts, -1);
                    keep = (int[])counts.Clone();
                }
                starts[s] = replayStart;
                keep[s] = Math.Clamp(start + count - Math.Max(start, replayStart), 1, count);
                if (decode && keep[s] < count)
                    throw new InvalidOperationException($"{Config.Architecture}: a decode step's rows reach before its call's replay start.");
                NoteReplaySkipped(slot, start, Math.Min(start + count, replayStart));
            }
            return starts == null ? null : (starts, keep);
        }

        /// <summary>Said once: the placement runs no row replay, so every layer runs over every position (exact prefill).</summary>
        private void NoteRowReplayOff(string where)
        {
            if (Interlocked.Exchange(ref s_replayPlacementNoted, 1) == 0)
                Console.Error.WriteLine($"[{Config.Architecture}] row replay is off for {where}: every layer runs over every " +
                    "position (exact prefill)");
        }

        /// <summary>The replay layer's attention input ran over every row: cut the step to the rows it keeps from here on
        /// (<see cref="GraphStep.ReplayKeep"/>), the family's per-row values and <paramref name="x"/> with it.</summary>
        private int ReplayCut(GraphStep step, int layer, int x)
        {
            if (step.ReplayKeep == null || step.RowsPruned || layer != RowReplay.Layer) return x;
            bool cut = false;
            for (int s = 0; s < step.Sequences; s++) cut |= step.ReplayKeep[s] < step.Counts[s];
            if (!cut) return x;
            step.PruneToTailRows(step.ReplayKeep);
            ReplayCutSteps++;
            CutReplayRows(step);
            return step.KeptRowsOf(x, Config.HiddenSize);
        }

        /// <summary>What a row replay changes in a step's emission (<see cref="PlanRowReplay"/>): per sequence the rows it keeps
        /// and whether its replay layers mask before a replay start ("" without a replay policy).</summary>
        private string RowReplayVariant(Slot[] slots, int[] counts, int[] starts)
        {
            RowReplayPolicy replay = RowReplay;
            if (!replay.Active) return "";
            var text = new System.Text.StringBuilder("|replay");
            for (int s = 0; s < counts.Length; s++)
            {
                Slot slot = slots[s];
                int replayStart = slot.ReplayCallEnd - replay.Keep;
                bool replays = counts[s] > 1 && slot.ReplayCallStart >= 0 && replayStart > slot.ReplayCallStart
                    && starts[s] >= slot.ReplayCallStart && starts[s] + counts[s] <= slot.ReplayCallEnd;
                text.Append(':').Append(replays ? Math.Clamp(starts[s] + counts[s] - Math.Max(starts[s], replayStart), 1, counts[s]) : 0);
            }
            return text.ToString();
        }

        /// <summary>Steps cut by a row replay (tests).</summary>
        internal int ReplayCutSteps { get; private set; }

        /// <summary>Positions [<paramref name="begin"/>, <paramref name="end"/>) of <paramref name="slot"/> were not computed by the
        /// replay layers (idempotent: a step traced twice records its span once).</summary>
        private static void NoteReplaySkipped(Slot slot, int begin, int end)
        {
            if (begin >= end) return;
            List<(int Begin, int End)> spans = slot.ReplaySkipped ??= new();
            for (int i = 0; i < spans.Count; i++)
            {
                var (b, e) = spans[i];
                if (begin > e || end < b) continue;
                spans[i] = (Math.Min(b, begin), Math.Max(e, end));
                return;
            }
            spans.Add((begin, end));
        }

        // ---------------------------------------------------------------- rewinds

        private static int s_replayRewindNoted;

        /// <summary>Whether a rewind to <paramref name="target"/> would have the next row's replay-layer window (positions
        /// (target - W, target), W the replay layer's sliding window; every earlier position without one) read a position the
        /// replay layers skipped: the caller re-prefills instead (said once).</summary>
        private bool ReplaySkipBlocks(List<(int Begin, int End)> skipped, int target)
        {
            if (skipped == null || skipped.Count == 0 || target <= 0 || !RowReplay.Active) return false;
            int window = SlidingWindow(RowReplay.Layer);
            long low = window > 0 ? (long)target - window + 1 : 0;
            foreach (var (b, e) in skipped)
            {
                if (Math.Max(b, low) >= Math.Min(e, target)) continue;
                if (Interlocked.Exchange(ref s_replayRewindNoted, 1) == 0)
                    Console.Error.WriteLine($"[{Config.Architecture}] row replay: a rewind to a position whose window reaches " +
                        "positions an earlier prompt skipped in the replay layers prefills again instead of reusing the cache");
                return true;
            }
            return false;
        }

        /// <summary>The skipped spans of a cache truncated to <paramref name="target"/> positions.</summary>
        private static void TrimReplaySkipped(List<(int Begin, int End)> skipped, int target)
        {
            if (skipped == null) return;
            skipped.RemoveAll(span => span.Begin >= target);
            for (int i = 0; i < skipped.Count; i++) skipped[i] = (skipped[i].Begin, Math.Min(skipped[i].End, target));
        }
    }
}
