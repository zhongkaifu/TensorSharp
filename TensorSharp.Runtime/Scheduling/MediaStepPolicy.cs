// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace TensorSharp.Runtime.Scheduling
{
    /// <summary>Which rows of a prompt's media one forward must hold together (<see cref="MediaStepPolicy"/>).</summary>
    public enum MediaStepKind
    {
        /// <summary>Media rows attend causally, as text: a prompt may be cut into forwards anywhere.</summary>
        Any,

        /// <summary>The rows of a media span read one another (an image's rows read their image's later rows): a span is
        /// one group.</summary>
        WholeSpans,

        /// <summary>The media rows inside one window of a fixed grid over the prompt's positions read one another, whatever
        /// spans they belong to: the media rows of a window, from the first to the last, are one group. The grid is over
        /// absolute positions (window k holds positions [k * rows, (k + 1) * rows)), so the groups of a prompt do not move
        /// with where a forward starts.</summary>
        JointWindows,
    }

    /// <summary>
    /// How a model's media rows bound the forwards a prompt is computed in. A row that reads rows AFTER it (an image row
    /// that attends its image's later rows) is right only when those rows are in its forward: a forward that ends between
    /// them leaves it computed without them, for good (its K/V rows are in the cache). So the positions such rows span are a
    /// group, and no forward of a prompt ends inside one. A model declares its groups
    /// (<see cref="IModelArchitecture.MediaStepPolicy"/>); everything that cuts a prompt into forwards follows them
    /// (<see cref="MediaStepPlanner"/>): the scheduler's steps, a lone request's and a request's beside others' alike, the
    /// executor's replays of a lost tail, the prefix a request continues from, and the model's own pieces of a forward. A
    /// prompt's answer then does not depend on what else the server was doing when it arrived.
    /// </summary>
    /// <param name="Kind">The groups.</param>
    /// <param name="WindowRows">The rows of a window of <see cref="MediaStepKind.JointWindows"/>; 0 otherwise.</param>
    public readonly record struct MediaStepPolicy(MediaStepKind Kind, int WindowRows = 0)
    {
        /// <summary>Causal media rows (and every model without media): no group.</summary>
        public static MediaStepPolicy Any => default;

        /// <summary><see cref="MediaStepKind.WholeSpans"/>.</summary>
        public static MediaStepPolicy WholeSpans => new(MediaStepKind.WholeSpans);

        /// <summary><see cref="MediaStepKind.JointWindows"/> over windows of <paramref name="rows"/> rows.</summary>
        public static MediaStepPolicy JointWindows(int rows)
            => rows > 0 ? new(MediaStepKind.JointWindows, rows) : throw new ArgumentOutOfRangeException(nameof(rows));

        /// <summary>Whether a prompt may be cut anywhere (no group).</summary>
        public bool CutsAnywhere => Kind == MediaStepKind.Any;

        public override string ToString() => Kind == MediaStepKind.JointWindows ? $"JointWindows({WindowRows})" : Kind.ToString();
    }

    /// <summary>
    /// Where a prompt with media may be cut, once for everything that cuts one (<see cref="MediaStepPolicy"/>). Pure
    /// functions of the prompt's spans and the model's policy: the same prompt gets the same groups in every plan.
    /// </summary>
    public static class MediaStepPlanner
    {
        /// <summary>A step that would end inside a group runs on through it when at most this many of its tokens (and an
        /// eighth of the group) lie before the group; with more before it, the step ends where the group starts and the next
        /// one takes the group. (A step of a few text tokens costs a whole forward pass; a step of many is worth its own.)</summary>
        public const int SmallLeadTokens = 64;

        private interface ISpans
        {
            int Count { get; }
            int Start(int index);
            int End(int index);
        }

        private readonly struct PromptSpans : ISpans
        {
            private readonly IReadOnlyList<PromptMediaSpan>? _spans;
            public PromptSpans(IReadOnlyList<PromptMediaSpan>? spans) => _spans = spans;
            public int Count => _spans?.Count ?? 0;
            public int Start(int index) => _spans![index].Start;
            public int End(int index) => _spans![index].End;
        }

        private readonly struct RecordSpans : ISpans
        {
            private readonly MediaSpanRecord[]? _spans;
            public RecordSpans(MediaSpanRecord[]? spans) => _spans = spans;
            public int Count => _spans?.Length ?? 0;
            public int Start(int index) => _spans![index].Start;
            public int End(int index) => _spans![index].End;
        }

        /// <summary>
        /// The group a cut at <paramref name="position"/> (between rows position - 1 and position) would split:
        /// <paramref name="groupStart"/> &lt; position &lt; <paramref name="groupEnd"/>. False when the cut splits none.
        /// </summary>
        public static bool TryGetSplitGroup(IReadOnlyList<PromptMediaSpan>? spans, MediaStepPolicy policy, int position,
            out int groupStart, out int groupEnd)
            => SplitGroup(new PromptSpans(spans), policy, position, out groupStart, out groupEnd);

        private static bool SplitGroup<T>(T spans, MediaStepPolicy policy, int position, out int groupStart, out int groupEnd)
            where T : struct, ISpans
        {
            groupStart = groupEnd = 0;
            int count = spans.Count;
            if (count == 0 || policy.CutsAnywhere) return false;
            if (policy.Kind == MediaStepKind.WholeSpans)
            {
                // Spans that overlap (none does today) are one group: grow the group until no span crosses its ends.
                int lo = int.MaxValue, hi = int.MinValue;
                bool grew = true;
                while (grew)
                {
                    grew = false;
                    for (int i = 0; i < count; i++)
                    {
                        int s = spans.Start(i), e = spans.End(i);
                        bool crosses = lo == int.MaxValue ? s < position && position < e : s < hi && e > lo && (s < lo || e > hi);
                        if (!crosses) continue;
                        lo = Math.Min(lo, s);
                        hi = Math.Max(hi, e);
                        grew = true;
                    }
                }
                if (lo == int.MaxValue) return false;
                groupStart = lo;
                groupEnd = hi;
                return true;
            }

            int rows = policy.WindowRows;
            if (rows <= 0 || position <= 0 || position % rows == 0) return false;   // a grid line splits no group
            return WindowGroup(spans, rows, position / rows, out groupStart, out groupEnd)
                && groupStart < position && position < groupEnd;
        }

        /// <summary>The media rows of window <paramref name="window"/> of the grid, first to last (the group of the window);
        /// false for a window without any.</summary>
        private static bool WindowGroup<T>(T spans, int rows, int window, out int groupStart, out int groupEnd)
            where T : struct, ISpans
        {
            long from = (long)window * rows, to = from + rows;
            int lo = int.MaxValue, hi = int.MinValue;
            for (int i = 0; i < spans.Count; i++)
            {
                int s = spans.Start(i), e = spans.End(i);
                if (e <= from || s >= to || e <= s) continue;
                lo = Math.Min(lo, (int)Math.Max(s, from));
                hi = Math.Max(hi, (int)Math.Min(e, to));
            }
            groupStart = lo == int.MaxValue ? 0 : lo;
            groupEnd = lo == int.MaxValue ? 0 : hi;
            return lo != int.MaxValue;
        }

        /// <summary>
        /// The tokens of a step that starts at <paramref name="start"/> and would take <paramref name="want"/> tokens, so
        /// that it ends inside no group: <paramref name="want"/> where its end splits none. Otherwise the step runs on to the
        /// group's end when few of its tokens lie before the group (<see cref="SmallLeadTokens"/>) and
        /// <paramref name="room"/> holds that; else it ends where the group starts. A step that starts at (or inside) a group
        /// takes the rest of the group whole; when <paramref name="room"/> does not hold it, the result is 0 and
        /// <paramref name="needed"/> the tokens the step must be able to take (the caller grants them or waits: a group is
        /// never cut).
        /// </summary>
        /// <param name="room">The most tokens the step may take (at least <paramref name="want"/>).</param>
        public static int StepTokens(IReadOnlyList<PromptMediaSpan>? spans, MediaStepPolicy policy, int start, int want, int room,
            out int needed)
        {
            needed = 0;
            var list = new PromptSpans(spans);
            if (want <= 0 || list.Count == 0 || policy.CutsAnywhere) return want;
            // (Each pass moves the step's end to a group's end, forward, or to a group's start, back: it settles.)
            for (int pass = 0; pass <= 2 * list.Count + 2; pass++)
            {
                if (!SplitGroup(list, policy, start + want, out int groupStart, out int groupEnd)) return want;
                int lead = Math.Max(0, groupStart - start), whole = groupEnd - start;
                bool smallLead = lead <= Math.Min(SmallLeadTokens, (groupEnd - groupStart) / 8);
                if (lead > 0 && (!smallLead || whole > room)) want = lead;
                else if (whole <= room) want = whole;
                else
                {
                    needed = whole;
                    return 0;
                }
            }
            return want;
        }

        /// <summary>
        /// A reusable prefix of <paramref name="reusable"/> tokens of a prompt with these spans, shortened so that it ends
        /// inside none of the prompt's groups: the rows of a group before such an end were computed without the prompt's
        /// rows after it, so the group is computed again from its start.
        /// </summary>
        public static int ClampReusablePrefix(IReadOnlyList<PromptMediaSpan>? spans, MediaStepPolicy policy, int reusable)
            => ClampPrefix(new PromptSpans(spans), policy, reusable);

        /// <summary><see cref="ClampReusablePrefix(IReadOnlyList{PromptMediaSpan}, MediaStepPolicy, int)"/> over the prefix
        /// tree's span records.</summary>
        internal static int ClampReusablePrefix(MediaSpanRecord[]? spans, MediaStepPolicy policy, int reusable)
            => ClampPrefix(new RecordSpans(spans), policy, reusable);

        private static int ClampPrefix<T>(T spans, MediaStepPolicy policy, int reusable) where T : struct, ISpans
        {
            if (reusable <= 0 || spans.Count == 0 || policy.CutsAnywhere) return Math.Max(0, reusable);
            // (A group's start splits no group of its own window; with overlapping spans it may split another: repeat.)
            for (int pass = 0; pass <= spans.Count; pass++)
            {
                if (!SplitGroup(spans, policy, reusable, out int groupStart, out _)) break;
                reusable = groupStart;
            }
            return Math.Max(0, reusable);
        }

        /// <summary>
        /// A prompt's spans as the caches that share K/V rows between requests name them (the prefix tree's records, the live
        /// cache, a drafter's context). Under <see cref="MediaStepKind.JointWindows"/> a media row reads the media rows AFTER
        /// it in its window, so its span alone does not say which rows its K/V are: a prompt with picture A, and one with A and
        /// then B in the same window, compute different rows for A. A span is therefore named window by window, each part by its
        /// content and by the media after it in its window. Two prompts share a part's rows only where both hold the same media
        /// to the end of the window, and a shared prefix may end on a grid line inside a span, whose rows before it read
        /// nothing after it. Under the other policies a span's rows are its own, and the spans stand for themselves.
        /// </summary>
        public static IReadOnlyList<PromptMediaSpan> CacheSpans(IReadOnlyList<PromptMediaSpan>? spans, MediaStepPolicy policy)
        {
            if (spans is not { Count: > 0 }) return Array.Empty<PromptMediaSpan>();
            if (policy.Kind != MediaStepKind.JointWindows) return spans;
            int rows = policy.WindowRows;
            var parts = new List<PromptMediaSpan>(spans.Count + 2);
            foreach (PromptMediaSpan span in spans)
                for (int from = span.Start, to; from < span.End; from = to)
                {
                    to = (int)Math.Min(span.End, ((long)(from / rows) + 1) * rows);
                    parts.Add(new PromptMediaSpan(from, to,
                        to - from == span.End - span.Start ? span.ContentId : $"{span.ContentId}+{from - span.Start}"));
                }
            parts.Sort((a, b) => a.Start.CompareTo(b.Start));
            string after = string.Empty;   // the media after part i in its window, the last part first
            for (int i = parts.Count - 1; i >= 0; i--)
            {
                PromptMediaSpan part = parts[i];
                if (i + 1 < parts.Count && parts[i + 1].Start / rows != part.Start / rows) after = string.Empty;
                if (after.Length > 0) parts[i] = part with { ContentId = $"{part.ContentId}|{after}" };
                after = $"{part.ContentId}@{part.Start}-{part.End};{after}";
            }
            return parts;
        }
    }
}
