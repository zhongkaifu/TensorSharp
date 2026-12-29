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
using System.Runtime.CompilerServices;

namespace TensorSharp.Runtime.Grammar
{
    /// <summary>
    /// Partially decoded UTF-8 sequence: the bits accumulated so far and how
    /// many continuation bytes are still outstanding.
    /// </summary>
    /// <remarks>
    /// Needed because a token's bytes may end mid-code-point. Byte-fallback
    /// vocabularies emit single bytes (<c>&lt;0xE4&gt;</c>), so a multi-byte
    /// character routinely spans several tokens; the grammar, which matches
    /// whole code points, must be able to say "this prefix is still viable"
    /// without having seen the full character yet.
    /// </remarks>
    public readonly struct PartialUtf8 : IEquatable<PartialUtf8>
    {
        /// <summary>Bits accumulated so far (unshifted).</summary>
        public readonly uint Value;

        /// <summary>Continuation bytes still expected; 0 = none, -1 = invalid.</summary>
        public readonly int Remaining;

        public PartialUtf8(uint value, int remaining) { Value = value; Remaining = remaining; }

        public static PartialUtf8 Empty => new PartialUtf8(0, 0);
        public bool IsInvalid => Remaining < 0;

        public bool Equals(PartialUtf8 other) => Value == other.Value && Remaining == other.Remaining;
        public override bool Equals(object? obj) => obj is PartialUtf8 p && Equals(p);
        public override int GetHashCode() => (int)(Value * 31) ^ Remaining;
    }

    /// <summary>
    /// A set of parser stacks, read from the top: the positions on top in ascending order, each with the set of the stacks that lie
    /// below it, and whether the empty stack is one of them.
    /// </summary>
    /// <remarks>
    /// Written out one by one, the stacks double with every level that a reply nests where two alternatives begin alike (the
    /// nodes of an expression that name their left side before their operator): 16,000 at fourteen levels. Of the levels here each is
    /// kept once, whatever lies on it. A set has one form only, so that states reached by different routes compare and hash equal.
    /// </remarks>
    internal sealed class StackSet
    {
        /// <summary>No stack, and the empty one alone.</summary>
        public static readonly StackSet None = new(false, [], []), Empty = new(true, [], []);

        public readonly bool HasEmpty;
        public readonly int[] Tops;
        public readonly StackSet[] Below;
        public readonly ulong Hash;

        public StackSet(int top, StackSet below) : this(false, [top], [below])
        {
        }

        private StackSet(bool hasEmpty, int[] tops, StackSet[] below)
        {
            (HasEmpty, Tops, Below) = (hasEmpty, tops, below);
            ulong hash = hasEmpty ? 3UL : 5UL;
            for (int i = 0; i < tops.Length; i++)
                hash = Mix(Mix(hash ^ (uint)tops[i]) ^ below[i].Hash);
            Hash = hash;

            static ulong Mix(ulong value)
            {
                value = (value ^ (value >> 32)) * 0x9E3779B97F4A7C15UL;
                return value ^ (value >> 29);
            }
        }

        /// <summary>The set of <paramref name="stacks"/>, each a top with what lies below it, and of the empty one.
        /// <paramref name="levels"/> goes up by the sets that are made below it.</summary>
        public static StackSet Of(List<(int Top, StackSet Below)> stacks, bool hasEmpty, ref int levels)
        {
            if (stacks.Count == 0) return hasEmpty ? Empty : None;
            if (stacks.Count == 1) return new(hasEmpty, [stacks[0].Top], [stacks[0].Below]);
            stacks.Sort(static (a, b) => a.Top.CompareTo(b.Top));
            int count = 0;
            for (int i = 0; i < stacks.Count; i++)
            {
                if (count > 0 && stacks[count - 1].Top == stacks[i].Top)
                    stacks[count - 1] = (stacks[i].Top, Union(stacks[count - 1].Below, stacks[i].Below, ref levels));
                else
                    stacks[count++] = stacks[i];
            }
            var (tops, below) = (new int[count], new StackSet[count]);
            for (int i = 0; i < count; i++)
                (tops[i], below[i]) = stacks[i];
            return new(hasEmpty, tops, below);
        }

        /// <summary>The stacks of both sets. (Without recursion: a reply may nest as deep as it is long.)</summary>
        private static StackSet Union(StackSet a, StackSet b, ref int levels)
        {
            if (ReferenceEquals(a, b)) return a;
            var (tops, below) = (new List<int>(a.Tops.Length + b.Tops.Length), new List<StackSet>(a.Tops.Length + b.Tops.Length));
            // Those that others wait for are made first; what two sets share is made once, however many ways lead to it.
            Dictionary<(StackSet, StackSet), StackSet>? known = null;
            Stack<(StackSet, StackSet)>? todo = null;
            while (true)
            {
                tops.Clear();
                below.Clear();
                bool waits = false;
                for (int i = 0, j = 0; i < a.Tops.Length || j < b.Tops.Length;)
                {
                    int left = i < a.Tops.Length ? a.Tops[i] : int.MaxValue, right = j < b.Tops.Length ? b.Tops[j] : int.MaxValue;
                    StackSet? under = left < right ? a.Below[i] : b.Below[j];
                    if (left == right && !ReferenceEquals(a.Below[i], under))
                    {
                        (StackSet, StackSet) pair = (a.Below[i], under);
                        if (!(known ??= new()).TryGetValue(pair, out under))
                        {
                            todo ??= new();
                            if (!waits) todo.Push((a, b));
                            waits = true;
                            todo.Push(pair);
                        }
                    }
                    tops.Add(Math.Min(left, right));
                    below.Add(under!);
                    if (left <= right) i++;
                    if (right <= left) j++;
                }
                if (!waits)
                {
                    levels++;
                    var union = new StackSet(a.HasEmpty || b.HasEmpty, tops.ToArray(), below.ToArray());
                    known?.Add((a, b), union);
                    if (todo == null || todo.Count == 0) return union;   // (the first pair is the last one made)
                }
                do (a, b) = todo!.Pop();
                while (known!.ContainsKey((a, b)));
            }
        }

        /// <summary>Whether two sets have the same stacks. (Without recursion as well.)</summary>
        public static bool Same(StackSet a, StackSet b)
        {
            HashSet<(StackSet, StackSet)>? seen = null;
            Stack<(StackSet, StackSet)>? todo = null;
            while (true)
            {
                if (!ReferenceEquals(a, b) && seen?.Add((a, b)) != false)
                {
                    if (a.Hash != b.Hash || a.HasEmpty != b.HasEmpty || !a.Tops.AsSpan().SequenceEqual(b.Tops)) return false;
                    // The last one that differs next, those before it later: most sets have only one.
                    int next = -1;
                    for (int i = 0; i < a.Below.Length; i++)
                    {
                        if (ReferenceEquals(a.Below[i], b.Below[i])) continue;
                        if (next >= 0 && !(ReferenceEquals(a.Below[i], a.Below[next]) && ReferenceEquals(b.Below[i], b.Below[next])))
                        {
                            seen ??= new();
                            (todo ??= new()).Push((a.Below[next], b.Below[next]));
                        }
                        next = i;
                    }
                    if (next >= 0)
                    {
                        (a, b) = (a.Below[next], b.Below[next]);
                        continue;
                    }
                }
                if (todo == null || todo.Count == 0) return true;
                (a, b) = todo.Pop();
            }
        }
    }

    /// <summary>
    /// The set of parser stacks a grammar can currently be in — the matcher's
    /// entire state, and the key its token masks are cached under.
    /// </summary>
    /// <remarks>
    /// A grammar is ambiguous in general, so the matcher tracks every viable
    /// parse simultaneously (a pushdown automaton with a set of stacks) rather
    /// than backtracking. Two states reached by different routes compare and
    /// hash equal, which is what lets the mask cache hit. An <b>empty</b> stack
    /// in the set means the grammar may legally end here.
    /// </remarks>
    public sealed class GrammarState : IEquatable<GrammarState>
    {
        internal readonly StackSet Stacks;

        /// <summary>Memoized transitions out of this state by code-point class (<see cref="GrammarMatcher.ClassOf"/>; null
        /// entries not yet computed), kept by the one <see cref="GrammarMaskCache"/> whose matcher made the state and read
        /// and written under its lock. On the state itself, so a mask walk follows an edge with an array read; and by
        /// class, so the ~25,000 distinct characters of a 248K vocabulary's tokens cost a JSON string state one transition
        /// each class (every character but a quote, a backslash and the controls), not one each character.</summary>
        internal GrammarState?[]? Next;

        /// <summary><see cref="Next"/> for a grammar with too many classes for an array a state.</summary>
        internal Dictionary<int, GrammarState>? WideNext;

        /// <summary>Memoized <see cref="GrammarMatcher.AcceptsPartial"/> by partial character
        /// (<see cref="GrammarMatcher.PartialSlot"/>): 0 not yet computed, 1 accepted, 2 rejected. Owned as <see cref="Next"/>.
        /// The characters' first bytes here; past a three- or four-byte character's second byte in
        /// <see cref="PartialAcceptsDeep"/>, which only a state whose walk goes inside such characters allocates.</summary>
        internal byte[]? PartialAccepts;

        /// <summary>See <see cref="PartialAccepts"/>.</summary>
        internal byte[]? PartialAcceptsDeep;

        internal GrammarState(StackSet stacks, int levels = 1) => (Stacks, Size) = (stacks, 128 + 144L * levels);

        /// <summary>About the bytes that the state takes before anything is memoized on it, with the levels of its stacks that were made for it.</summary>
        internal long Size { get; }

        /// <summary>Drop what is memoized on the state.</summary>
        internal void Forget()
        {
            Next = null;
            WideNext = null;
            PartialAccepts = PartialAcceptsDeep = null;
        }

        /// <summary>No viable parse remains: nothing can be accepted from here.</summary>
        public bool IsDead => Stacks.Tops.Length == 0 && !Stacks.HasEmpty;

        /// <summary>True when the grammar may terminate in this state.</summary>
        public bool CanTerminate => Stacks.HasEmpty;

        public bool Equals(GrammarState? other) => other is not null && StackSet.Same(Stacks, other.Stacks);
        public override bool Equals(object? obj) => Equals(obj as GrammarState);
        public override int GetHashCode() => (int)Stacks.Hash;
    }

    /// <summary>
    /// Advances a <see cref="Grammar"/> over code points and computes, for any
    /// state, which characters may come next. Pure and stateless with respect to
    /// a request: every method takes and returns a <see cref="GrammarState"/>,
    /// so states can be cached, shared and rolled back (needed for speculative
    /// decoding, where drafted tokens are provisionally accepted and may be
    /// rejected).
    /// </summary>
    public sealed class GrammarMatcher
    {
        private readonly Grammar _grammar;

        public GrammarMatcher(Grammar grammar)
        {
            _grammar = grammar ?? throw new ArgumentNullException(nameof(grammar));
            InitialState = BuildInitialState();
            _classStarts = BuildClassStarts(grammar);
            // Classes of the Basic Multilingual Plane by table (nearly every character of a vocabulary), the rest by search.
            if (_classStarts.Length <= ushort.MaxValue)
            {
                _bmpClass = new ushort[0x10000];
                for (int cls = 0; cls < _classStarts.Length; cls++)
                {
                    uint from = _classStarts[cls], to = cls + 1 < _classStarts.Length ? _classStarts[cls + 1] : 0x10000;
                    for (uint c = from; c < Math.Min(to, 0x10000u); c++) _bmpClass[c] = (ushort)cls;
                }
            }
        }

        // ---- code-point classes ----
        //
        // A code point reaches the grammar only through MatchChar, which compares it with the bounds of char elements
        // (a value, or an inclusive range). Between two consecutive bounds every comparison comes out the same, so every
        // code point of such an interval -- a class -- advances any state to the same state. Transitions are memoized by
        // class (GrammarMaskCache), which makes them exact for every code point of the class.

        /// <summary>First code point of each class, ascending from 0.</summary>
        private readonly uint[] _classStarts;
        private readonly ushort[]? _bmpClass;

        /// <summary>The bytes of the table of classes that every matcher has.</summary>
        internal const int TableBytes = 2 * 0x10000;

        /// <summary>Number of code-point classes.</summary>
        internal int ClassCount => _classStarts.Length;

        /// <summary>The class of <paramref name="codePoint"/>: every code point of a class matches every char element alike.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal int ClassOf(uint codePoint) =>
            codePoint < 0x10000 && _bmpClass != null ? _bmpClass[codePoint] : SearchClass(codePoint);

        private int SearchClass(uint codePoint)
        {
            // The last start at or below the code point.
            int index = Array.BinarySearch(_classStarts, codePoint);
            return index >= 0 ? index : ~index - 1;
        }

        private static uint[] BuildClassStarts(Grammar grammar)
        {
            var bounds = new SortedSet<uint> { 0 };
            void Bound(uint value) { if (value <= Grammar.ControlMark) bounds.Add(value); }
            for (int p = 0; p < grammar.ElementCount; p++)
            {
                GrammarElement e = grammar[p];
                bool ranged = p + 1 < grammar.ElementCount && grammar[p + 1].Type == GrammarElementType.CharRngUpper;
                if (ranged)
                {
                    // MatchChar reads any element before an upper bound as the range's lower bound.
                    Bound(e.Value);
                    if (grammar[p + 1].Value < 0x10FFFF) Bound(grammar[p + 1].Value + 1);
                }
                else if (e.Type is GrammarElementType.Char or GrammarElementType.CharNot or GrammarElementType.CharAlt
                         or GrammarElementType.CharRngUpper)
                {
                    Bound(e.Value);
                    if (e.Value < 0x10FFFF) Bound(e.Value + 1);
                }
            }
            Bound(Grammar.ControlMark);
            var starts = new uint[bounds.Count];
            bounds.CopyTo(starts);
            return starts;
        }

        /// <summary>
        /// The slot of a partial character in <see cref="GrammarState.PartialAccepts"/> (0 up to <see cref="PartialSlots"/>)
        /// or, from <see cref="PartialSlots"/> on, in <see cref="GrammarState.PartialAcceptsDeep"/>; -1 for none. The strict
        /// decoder (<see cref="TryFeedByte"/>) leaves a code point's bits above the outstanding continuation bytes: below
        /// 0x20 after a two-byte lead, up to 0x10F with two bytes to come, 4 with three, and from 0x20 to 0x43FF with one
        /// byte to come inside a three- or four-byte character.
        /// </summary>
        internal static int PartialSlot(PartialUtf8 partial) => partial.Remaining switch
        {
            1 when partial.Value < 0x20 => (int)partial.Value,
            2 when partial.Value <= 0x10F => 0x20 + (int)partial.Value,
            3 when partial.Value <= 4 => 0x20 + 0x110 + (int)partial.Value,
            1 when partial.Value <= 0x43FF => PartialSlots + (int)partial.Value - 0x20,
            _ => -1,
        };

        /// <summary>Size of <see cref="GrammarState.PartialAccepts"/>.</summary>
        internal const int PartialSlots = 0x20 + 0x110 + 5;

        /// <summary>Size of <see cref="GrammarState.PartialAcceptsDeep"/>.</summary>
        internal const int DeepPartialSlots = 0x4400 - 0x20;

        public Grammar Grammar => _grammar;

        /// <summary>State before any character has been matched.</summary>
        public GrammarState InitialState { get; }

        private GrammarState BuildInitialState()
        {
            var expansion = new Expansion(_grammar);
            expansion.Enter((int)_grammar.RootRuleId, StackSet.Empty);
            return expansion.ToState();
        }

        /// <summary>
        /// The stacks that some lead to once every rule on top of them is
        /// entered, down to a terminal on each or to the empty one. Mirrors
        /// llama.cpp's <c>llama_grammar_advance_stack</c>.
        /// </summary>
        private struct Expansion(Grammar grammar)
        {
            // Every stack met so far (what comes after _next still to be looked at), and by themselves those that end in a terminal.
            private readonly List<(int Top, StackSet Below)> _met = new(8), _terminals = new(4);
            private HashSet<(int, StackSet)>? _known;
            private int _next, _levels = 1;
            private bool _hasEmpty;

            /// <summary>Go on at <paramref name="pos"/>, which may be the end of its sequence, with <paramref name="below"/> beneath.</summary>
            public void Go(int pos, StackSet below)
            {
                if (!grammar.IsEndOfSequence(pos))
                {
                    Meet(pos, below);
                    return;
                }
                _hasEmpty |= below.HasEmpty;
                for (int i = 0; i < below.Tops.Length; i++)
                    Meet(below.Tops[i], below.Below[i]);
            }

            /// <summary>Enter each alternate of a rule.</summary>
            public void Enter(int rule, StackSet below)
            {
                for (int start = grammar.RuleStart(rule); ; start++)
                {
                    Go(start, below);
                    while (!grammar.IsEndOfSequence(start)) start++;
                    if (grammar[start].Type != GrammarElementType.Alt) return;
                }
            }

            private void Meet(int top, StackSet below)
            {
                if (_known != null)
                {
                    if (!_known.Add((top, below))) return;
                }
                else
                {
                    foreach ((int Top, StackSet Below) met in _met)
                        if (met.Top == top && ReferenceEquals(met.Below, below)) return;
                    if (_met.Count == 32) _known = new(_met) { (top, below) };
                }
                _met.Add((top, below));
            }

            public GrammarState ToState()
            {
                while (_next < _met.Count)
                {
                    (int pos, StackSet below) = _met[_next++];
                    GrammarElement e = grammar[pos];
                    switch (e.Type)
                    {
                        case GrammarElementType.RuleRef:
                            // What follows the non-terminal stays below its rule; a last one needs no way back.
                            if (!grammar.IsEndOfSequence(pos + 1))
                            {
                                below = new StackSet(pos + 1, below);
                                _levels++;
                            }
                            Enter((int)e.Value, below);
                            break;
                        case GrammarElementType.Char:
                        case GrammarElementType.CharNot:
                        case GrammarElementType.CharAny:
                            _terminals.Add((pos, below));
                            break;
                        default:
                            throw new InvalidOperationException(
                                $"grammar stack left on element type {e.Type} at {pos}");
                    }
                }
                StackSet stacks = StackSet.Of(_terminals, _hasEmpty, ref _levels);
                return new GrammarState(stacks, _levels + stacks.Tops.Length / 8);
            }
        }

        /// <summary>
        /// Match <paramref name="codePoint"/> against the char element at
        /// <paramref name="pos"/>, walking the whole class
        /// (<c>[a-z0-9_]</c> is one element run). Returns whether it matched and
        /// the position just past the class.
        /// </summary>
        private (bool Matched, int Next) MatchChar(int pos, uint codePoint)
        {
            GrammarElement e = _grammar[pos];
            // What takes any character, or any but some, takes text.
            if (codePoint == Grammar.ControlMark && e.Type != GrammarElementType.Char) return (false, pos);
            bool isPositive = e.Type == GrammarElementType.Char ||
                              e.Type == GrammarElementType.CharAny;
            bool found = false;
            int p = pos;
            do
            {
                if (_grammar[p + 1].Type == GrammarElementType.CharRngUpper)
                {
                    found = found || (_grammar[p].Value <= codePoint && codePoint <= _grammar[p + 1].Value);
                    p += 2;
                }
                else if (_grammar[p].Type == GrammarElementType.CharAny)
                {
                    found = true;
                    p += 1;
                }
                else
                {
                    found = found || _grammar[p].Value == codePoint;
                    p += 1;
                }
            }
            while (_grammar[p].Type == GrammarElementType.CharAlt);

            return (found == isPositive, p);
        }

        /// <summary>
        /// Could <b>some</b> completion of a partially decoded code point satisfy
        /// the class at <paramref name="pos"/>? Used to keep a token alive whose
        /// bytes end mid-character.
        /// </summary>
        private bool MatchPartialChar(int pos, PartialUtf8 partial)
        {
            int remaining = partial.Remaining;
            if (remaining < 1 || remaining > 3) return false;

            // UTF-8 prefixes bound a contiguous interval, but only Unicode
            // scalars in that interval can be completed by the strict decoder.
            uint low = partial.Value << (remaining * 6);
            uint high = Math.Min(low | ((1u << (remaining * 6)) - 1), 0x10FFFFu);
            if (low == 0)
                low = remaining switch { 1 => 0x80, 2 => 0x800, 3 => 0x10000, _ => 0 };
            if (low > high) return false;
            return (low <= 0xD7FF && PartialRangeMatches(pos, low, Math.Min(high, 0xD7FFu))) ||
                   (high >= 0xE000 && PartialRangeMatches(pos, Math.Max(low, 0xE000u), high));
        }

        private bool PartialRangeMatches(int pos, uint low, uint high)
        {
            if (low > high) return false;
            GrammarElement first = _grammar[pos];
            if (first.Type == GrammarElementType.CharAny) return true;
            bool positive = first.Type == GrammarElementType.Char;
            uint cursor = low;
            do
            {
                // Negated classes need the union of every forbidden interval.
                // A single non-overlap proves nothing: a later alternative may
                // cover the entire prefix range. Extend coverage from the first
                // remaining scalar; stop when any gap admits a completion.
                bool covered = false;
                uint through = cursor;
                int p = pos;
                do
                {
                    uint start = _grammar[p].Value, end = start;
                    if (_grammar[p + 1].Type == GrammarElementType.CharRngUpper)
                    {
                        end = _grammar[p + 1].Value;
                        p += 2;
                    }
                    else p++;
                    if (positive && Overlaps(start, end, low, high)) return true;
                    if (!positive && start <= cursor && end >= cursor)
                    {
                        covered = true;
                        through = Math.Max(through, end);
                    }
                }
                while (_grammar[p].Type == GrammarElementType.CharAlt);
                if (positive) return false;
                if (!covered) return true;
                if (through >= high) return false;
                cursor = through + 1;
            }
            while (cursor <= high);
            return false;
        }

        private static bool Overlaps(uint lo1, uint hi1, uint lo2, uint hi2) =>
            lo1 <= hi2 && lo2 <= hi1;

        /// <summary>Advance the state by one complete code point.</summary>
        public GrammarState AcceptCodePoint(GrammarState state, uint codePoint)
        {
            var expansion = new Expansion(_grammar);
            StackSet stacks = state.Stacks;
            for (int i = 0; i < stacks.Tops.Length; i++)
            {
                var (matched, after) = MatchChar(stacks.Tops[i], codePoint);
                if (matched) expansion.Go(after, stacks.Below[i]);
            }
            return expansion.ToState();
        }

        /// <summary>
        /// True if the state could still be viable with a code point that is
        /// only partially decoded.
        /// </summary>
        public bool AcceptsPartial(GrammarState state, PartialUtf8 partial)
        {
            if (partial.IsInvalid) return false;
            if (partial.Remaining == 0) return !state.IsDead;
            foreach (int top in state.Stacks.Tops)
                if (MatchPartialChar(top, partial)) return true;
            return false;
        }

        /// <summary>
        /// Feed raw UTF-8 bytes, carrying any incomplete trailing code point out
        /// through <paramref name="partial"/>. Returns the dead state as soon as
        /// the input stops being derivable.
        /// </summary>
        public GrammarState AcceptBytes(GrammarState state, ReadOnlySpan<byte> bytes, ref PartialUtf8 partial)
        {
            foreach (byte b in bytes)
            {
                if (!TryFeedByte(ref partial, b, out uint codePoint, out bool complete))
                    return new GrammarState(StackSet.None);
                if (!complete) continue;
                state = AcceptCodePoint(state, codePoint);
                if (state.IsDead) return state;
            }
            return state;
        }

        /// <summary>
        /// Push one byte into a UTF-8 decoder. Returns false on a malformed
        /// sequence; on success <paramref name="complete"/> says whether a code
        /// point finished.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static bool TryFeedByte(ref PartialUtf8 partial, byte b, out uint codePoint, out bool complete)
        {
            codePoint = 0;
            complete = false;
            if (partial.IsInvalid) return false;

            if (partial.Remaining == 0)
            {
                if (b < 0x80) { codePoint = b; complete = true; return true; }
                if (b >= 0xC2 && b <= 0xDF) { partial = new PartialUtf8((uint)(b & 0x1F), 1); return true; }
                if (b >= 0xE0 && b <= 0xEF) { partial = new PartialUtf8((uint)(b & 0x0F), 2); return true; }
                if (b >= 0xF0 && b <= 0xF4) { partial = new PartialUtf8((uint)(b & 0x07), 3); return true; }
                if (b == GrammarTokenVocabulary.ControlByte) { codePoint = Grammar.ControlMark; complete = true; return true; }
                return false;   // stray continuation, overlong lead, or above U+10FFFF
            }

            if ((b & 0xC0) != 0x80) return false;   // expected a continuation byte
            // Reject impossible prefixes immediately, before a byte-fallback
            // token can commit them. Three-byte sequences starting E0 need
            // A0..BF; ED must stay below the UTF-16 surrogate range. Four-byte
            // sequences starting F0/F4 have the Unicode scalar bounds below.
            // After a valid four-byte first continuation Value is >= 0x10,
            // so it cannot be confused with the E0/ED prefixes at Remaining=2.
            if (partial.Remaining == 2 &&
                ((partial.Value == 0 && b < 0xA0) || (partial.Value == 0xD && b >= 0xA0))) return false;
            if (partial.Remaining == 3 &&
                ((partial.Value == 0 && b < 0x90) || (partial.Value == 4 && b > 0x8F))) return false;
            uint value = (partial.Value << 6) | (uint)(b & 0x3F);
            int remaining = partial.Remaining - 1;
            if (remaining == 0)
            {
                if (value > 0x10FFFF || (value >= 0xD800 && value <= 0xDFFF)) return false;
                partial = PartialUtf8.Empty;
                codePoint = value;
                complete = true;
                return true;
            }
            partial = new PartialUtf8(value, remaining);
            return true;
        }
    }

    internal sealed class IntArrayComparer : IEqualityComparer<int[]>
    {
        public static readonly IntArrayComparer Instance = new();

        public bool Equals(int[]? a, int[]? b)
        {
            if (ReferenceEquals(a, b)) return true;
            if (a is null || b is null || a.Length != b.Length) return false;
            for (int i = 0; i < a.Length; i++)
                if (a[i] != b[i]) return false;
            return true;
        }

        public int GetHashCode(int[] a)
        {
            unchecked
            {
                int h = 17;
                foreach (int v in a) h = h * 31 + v;
                return h;
            }
        }
    }
}
