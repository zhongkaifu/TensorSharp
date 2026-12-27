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
using System.Globalization;
using System.Linq;
using System.Text;

namespace TensorSharp.Runtime.Grammar
{
    /// <summary>
    /// Translates the regular-expression subset that appears in JSON Schema
    /// <c>pattern</c> keywords into GBNF rules: the JSON text, without its
    /// quotes, of the strings that the patterns match.
    /// </summary>
    /// <remarks>
    /// Supported, as ECMA-262 defines them: literals, <c>.</c>, character
    /// classes, the <c>\d \w \s</c> shorthands and their negations, groups,
    /// alternation, and the <c>* + ? {m} {m,} {m,n}</c> quantifiers. A pattern
    /// may match anywhere in the string, as JSON Schema has it: only <c>^</c>
    /// and <c>$</c> hold an alternative to the string's beginning and end.
    /// <para>
    /// The pattern speaks of the string and the grammar of its JSON text, where
    /// a quote, a backslash and a line break are written with a backslash.
    /// </para>
    /// <para>
    /// The rules are the states of a deterministic automaton: at every character
    /// a string is in one of them, in however many ways it may match. Written as
    /// a grammar of its own shape, a pattern without <c>^</c> begins to match at
    /// every character, and each beginning counts its own repetitions: a token
    /// of <c>.{10,2000}</c> took up to 0.2 s. What an automaton of a sensible
    /// size cannot tell apart is not translated.
    /// </para>
    /// <para>
    /// Nor is anything else — backreferences, lookaround, non-greedy quantifiers,
    /// named groups, anchors inside the pattern, unicode property escapes. The
    /// caller falls back to a string without the pattern: an approximate grammar
    /// would risk rejecting valid output, which is the one failure mode
    /// constrained decoding must not have.
    /// </para>
    /// </remarks>
    internal static class RegexToGbnf
    {
        /// <summary>
        /// A pattern in its parts; or null, and in <paramref name="failReason"/>
        /// the construct that has no translation, so the caller can tell the
        /// operator why the pattern is not enforced.
        /// </summary>
        public static Node? Parse(string pattern, out string? failReason)
        {
            failReason = null;
            try
            {
                return new Parser(pattern).Pattern();
            }
            catch (NotSupportedException ex)
            {
                failReason = ex.Message;
                return null;
            }
        }

        /// <summary>
        /// The rules of the strings that every one of <paramref name="patterns"/> matches and that have from
        /// <paramref name="minLength"/> to <paramref name="maxLength"/> characters (-1: any number). The string's own is
        /// <paramref name="name"/> followed by <c>_0</c>; they refer to the schema grammar's rule <c>char</c>. Null, and why,
        /// where they would have more than <paramref name="most"/> alternatives or take more than is left of
        /// <paramref name="effort"/>, or where there is no such string.
        /// </summary>
        public static List<(string Name, string Body)>? Rules(IEnumerable<Node> patterns, int minLength, int maxLength, string name,
            int most, Effort effort, out string? failReason)
        {
            failReason = null;
            if (minLength > 0 || maxLength >= 0) patterns = patterns.Append(OfLength(minLength, maxLength));
            try
            {
                return new Automaton(patterns, effort).Rules(name, most);
            }
            catch (NotSupportedException ex)
            {
                failReason = ex.Message;
                return null;
            }
        }

        /// <summary>The elementary operations that all patterns of a schema may take: about half a second.</summary>
        internal sealed class Effort
        {
            public int Left = 20_000_000;
        }

        private const int LastCodePoint = 0x10FFFF;

        /// <summary>The most places of a pattern whose counts are written out; a count with a higher maximum has none.</summary>
        private const int MostPlaces = 200_000;

        // ---- a pattern's parts

        internal abstract record Node;

        /// <summary>One character of a set.</summary>
        private sealed record One((int From, int To)[] Of) : Node;

        /// <summary>One part after the other (of none: nothing).</summary>
        private sealed record Sequence(params Node[] Parts) : Node;

        private sealed record Either(params Sequence[] Parts) : Node;

        /// <summary>A part several times; <paramref name="Max"/> -1: without an end.</summary>
        private sealed record Repeated(Node Part, int Min, int Max) : Node;

        /// <summary>Whatever the string goes on with: nothing after it is looked at.</summary>
        private sealed record Rest : Node;

        private static readonly One AnyCharacter = new(new[] { (0, LastCodePoint) });

        private static Node OfLength(int min, int max) =>
            max < 0 ? new Sequence(new Repeated(AnyCharacter, min, min), new Rest()) : new Repeated(AnyCharacter, min, max);

        /// <summary>The code points outside <paramref name="set"/>, as ranges in order that do not touch.</summary>
        private static (int From, int To)[] AllBut(IEnumerable<(int From, int To)> set)
        {
            var others = new List<(int From, int To)>();
            int next = 0;
            foreach ((int from, int to) in set.OrderBy(range => range.From))
            {
                if (from > next) others.Add((next, from - 1));
                next = Math.Max(next, to + 1);
            }
            if (next <= LastCodePoint) others.Add((next, LastCodePoint));
            return others.ToArray();
        }

        private sealed class Parser
        {
            /// <summary>Groups inside groups, each a call inside a call.</summary>
            private const int DeepestGroup = 100;

            private static readonly (int From, int To)[] Digits = { ('0', '9') };
            private static readonly (int From, int To)[] WordCharacters = { ('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z') };
            private static readonly (int From, int To)[] LineEnds = { ('\n', '\n'), ('\r', '\r'), (0x2028, 0x2029) };
            private static readonly (int From, int To)[] Spaces =
            {
                ('\t', '\r'), (' ', ' '), (0xA0, 0xA0), (0x1680, 0x1680), (0x2000, 0x200A), (0x2028, 0x2029),
                (0x202F, 0x202F), (0x205F, 0x205F), (0x3000, 0x3000), (0xFEFF, 0xFEFF),
            };

            private readonly string _s;
            private int _i;
            private int _depth;

            public Parser(string s) { _s = s; }

            private char Cur => At(0);

            private char At(int offset) => _i + offset < _s.Length ? _s[_i + offset] : '\0';

            private bool Take(char c)
            {
                if (_i >= _s.Length || _s[_i] != c) return false;
                _i++;
                return true;
            }

            /// <summary>The next code point of the pattern.</summary>
            private int Next()
            {
                char c = _s[_i++];
                return char.IsHighSurrogate(c) && char.IsLowSurrogate(Cur) ? char.ConvertToUtf32(c, _s[_i++]) : c;
            }

            public Node Pattern()
            {
                // Alternatives with the same anchors share what may stand before them and after.
                var alternatives = new List<(bool Begins, bool Ends, Sequence Part)>();
                do
                {
                    bool begins = Take('^');
                    Sequence part = Parts();
                    alternatives.Add((begins, Take('$'), part));
                }
                while (Take('|'));
                if (_i < _s.Length) throw new NotSupportedException(Cur == ')' ? "unbalanced group" : "anchor inside the pattern");
                return new Either(alternatives.GroupBy(one => (one.Begins, one.Ends), one => one.Part).Select(some => new Sequence(
                    some.Key.Begins ? new Sequence() : new Repeated(AnyCharacter, 0, -1),
                    new Either(some.ToArray()),
                    some.Key.Ends ? new Sequence() : new Rest())).ToArray());
            }

            private Sequence Parts()
            {
                var parts = new List<Node>();
                while (_i < _s.Length && Cur is not ('|' or ')' or '^' or '$')) parts.Add(Quantified(Atom()));
                return new Sequence(parts.ToArray());
            }

            private Node Atom()
            {
                switch (Cur)
                {
                    case '(':
                        return Group();
                    case '[':
                        return new One(Class());
                    case '\\':
                        return new One(Escape());
                    case '.':
                        _i++;
                        return new One(AllBut(LineEnds));
                    case '*' or '+' or '?' or '{':
                        throw new NotSupportedException("quantifier with no atom");
                    default:
                        int c = Next();
                        return new One(new[] { (c, c) });
                }
            }

            private Node Group()
            {
                _i++;
                if (Take('?') && !Take(':')) throw new NotSupportedException("lookaround or named group");
                if (++_depth > DeepestGroup) throw new NotSupportedException("groups nested too deep");
                var alternatives = new List<Sequence>();
                do alternatives.Add(Parts());
                while (Take('|'));
                if (!Take(')')) throw new NotSupportedException(_i < _s.Length ? "anchor inside the pattern" : "unbalanced group");
                _depth--;
                return new Either(alternatives.ToArray());
            }

            private Node Quantified(Node atom)
            {
                int min, max;
                if (Take('*')) (min, max) = (0, -1);
                else if (Take('+')) (min, max) = (1, -1);
                else if (Take('?')) (min, max) = (0, 1);
                else if (Take('{'))
                {
                    min = max = Count();
                    if (Take(',')) max = Cur == '}' ? -1 : Count();
                    if (!Take('}')) throw new NotSupportedException("brace that is no quantifier");
                    if (max >= 0 && max < min) throw new NotSupportedException("count that ends before it begins");
                    if (max > MostPlaces) max = -1;
                }
                else
                {
                    return atom;
                }

                if (Cur == '?')
                    throw new NotSupportedException("non-greedy quantifier");
                return new Repeated(atom, min, max);
            }

            private int Count()
            {
                int start = _i;
                while (char.IsAsciiDigit(Cur)) _i++;
                return int.TryParse(_s.AsSpan(start, _i - start), NumberStyles.None, CultureInfo.InvariantCulture, out int count)
                    ? count
                    : throw new NotSupportedException("brace that is no quantifier");
            }

            // ---- sets of characters, as inclusive ranges of code points

            private (int From, int To)[] Class()
            {
                _i++;   // '['
                bool negated = Take('^');
                // Of `[]a]` ECMA-262 reads a class of nothing, others one of two characters.
                if (Cur == ']') throw new NotSupportedException("empty character class");
                var set = new List<(int From, int To)>();
                while (!Take(']'))
                {
                    if (_i >= _s.Length) throw new NotSupportedException("unterminated character class");
                    (int From, int To)[] low = ClassAtom();
                    set.AddRange(low);
                    if (Cur != '-' || At(1) is ']' or '\0') continue;
                    _i++;
                    (int From, int To)[] high = ClassAtom();
                    if (IsOne(low) && IsOne(high))
                    {
                        if (high[0].To < low[0].From) throw new NotSupportedException("range that ends before it begins");
                        set.Add((low[0].From, high[0].To));
                    }
                    else   // no range has a set for its end: the dash is one more character
                    {
                        set.Add(('-', '-'));
                        set.AddRange(high);
                    }
                }
                return negated ? AllBut(set) : set.ToArray();
            }

            private (int From, int To)[] ClassAtom()
            {
                if (Cur == '\\') return Escape();
                int c = Next();
                return new[] { (c, c) };
            }

            private static bool IsOne((int From, int To)[] set) => set.Length == 1 && set[0].From == set[0].To;

            /// <summary>What a backslash and the character behind it stand for.</summary>
            private (int From, int To)[] Escape()
            {
                _i++;   // backslash
                if (_i >= _s.Length) throw new NotSupportedException("trailing backslash");
                int c = Next();
                switch (c)
                {
                    case 'd': return Digits;
                    case 'D': return AllBut(Digits);
                    case 'w': return WordCharacters;
                    case 'W': return AllBut(WordCharacters);
                    case 's': return Spaces;
                    case 'S': return AllBut(Spaces);
                    case 'n': c = '\n'; break;
                    case 'r': c = '\r'; break;
                    case 't': c = '\t'; break;
                    case 'f': c = '\f'; break;
                    case 'v': c = '\v'; break;
                    case '0' when !char.IsAsciiDigit(Cur): c = 0; break;
                    case 'x': c = Hex(2); break;
                    case 'u':
                        c = Hex(4);
                        if (char.IsHighSurrogate((char)c) && Cur == '\\' && At(1) == 'u')
                        {
                            _i += 2;
                            int low = Hex(4);
                            if (!char.IsLowSurrogate((char)low)) throw new NotSupportedException("half a surrogate pair");
                            c = char.ConvertToUtf32((char)c, (char)low);
                        }
                        break;
                    default:
                        if (c >= 0x80 || char.IsAsciiLetterOrDigit((char)c))
                            throw new NotSupportedException($"unsupported escape \\{char.ConvertFromUtf32(c is >= 0xD800 and <= 0xDFFF ? 0xFFFD : c)}");
                        break;
                }
                return new[] { (c, c) };
            }

            private int Hex(int digits)
            {
                if (_i + digits > _s.Length || !_s.Substring(_i, digits).All(char.IsAsciiHexDigit)) throw new NotSupportedException("bad \\u or \\x escape");
                int c = int.Parse(_s.AsSpan(_i, digits), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture);
                _i += digits;
                return c;
            }
        }

        /// <summary>The patterns as places that a string may stand at, and the sets of places that it may stand at together.</summary>
        private sealed class Automaton
        {
            /// <summary>The elementary operations that one translation may take: about a tenth of a second.</summary>
            private const int MostWork = 5_000_000;

            /// <summary>The characters that alternatives share before they part, in groups inside groups together: each is a call
            /// inside a call.</summary>
            private const int MostShared = 200;

            /// <summary>What a JSON string never holds as it is: control characters, the quote and the backslash, and half a
            /// surrogate pair. (Nor DEL, as in the rule <c>char</c>.)</summary>
            private static readonly (int From, int To)[] NotAsItself =
                { (0, 0x1F), ('"', '"'), ('\\', '\\'), (0x7F, 0x7F), (0xD800, 0xDFFF) };

            /// <summary>What it writes with a backslash, and the letter behind it, as a GBNF class has it.</summary>
            private static readonly (char Char, string Letter)[] Escaped =
                { ('"', "\\\""), ('\\', "\\\\"), ('\b', "b"), ('\f', "f"), ('\n', "n"), ('\r', "r"), ('\t', "t") };

            // A place: the characters that lead on from it (null: none do), where they lead or, without characters, where the
            // string stands at the same time (nowhere: it may end here), and the pattern it is of.
            private readonly List<(int From, int To)[]?> _characters = new();
            private readonly List<int[]> _next = new();
            private readonly List<int> _pattern = new();
            private readonly HashSet<int> _rests = new();
            private readonly List<int> _starts = new();
            private readonly Effort _effort;
            private int _work;
            private int _shared;

            // Of a part that may come several times each copy has places of its own: the place in its first copy that one is like, and
            // for each repetition around it how much it allows to follow. Of two places alike, one that allows as much of each as the
            // other makes that one superfluous: `(\w+ ?){1,300}` has not every division of its text into words to follow, only the shortest.
            private readonly List<int> _like = new();
            private readonly List<int[]> _allows = new();

            // The characters that every place treats alike are one kind; a place's kinds are those that JSON can write.
            private readonly List<List<(int From, int To)>> _kinds = new();
            private readonly int[][] _kindsOf;

            // The automaton's states: the places that a string may stand at together.
            private readonly List<int[]> _states = new();
            private readonly Dictionary<int[], int> _numbers = new(IntArrayComparer.Instance);
            private readonly int[] _seen;
            private int _round;

            public Automaton(IEnumerable<Node> patterns, Effort effort)
            {
                _effort = effort;
                foreach (Node pattern in patterns)
                    _starts.Add(Before(pattern, Place(null)));   // (`_starts.Count` is the pattern's number while its places are made)
                _kindsOf = SortCharacters();
                _seen = new int[_next.Count];
            }

            private void Work(int amount)
            {
                if ((_work += amount) > MostWork || (_effort.Left -= amount) < 0) throw new NotSupportedException("too large");
            }

            private int Place((int From, int To)[]? characters, params int[] next)
            {
                _characters.Add(characters);
                _like.Add(_next.Count);
                _next.Add(next);
                _pattern.Add(_starts.Count);
                _allows.Add(Array.Empty<int>());
                return _next.Count - 1;
            }

            /// <summary>The place before <paramref name="node"/>, after which the string stands at <paramref name="next"/>.</summary>
            private int Before(Node node, int next)
            {
                Work(1);
                if (_next.Count > MostPlaces) throw new NotSupportedException("too large");
                switch (node)
                {
                    case One one:
                        return Place(one.Of, next);
                    case Sequence sequence:
                        return BeforeRest(sequence, 0, next);
                    case Either either:
                        return BeforeOneOf(either.Parts, 0, next);
                    case Repeated repeated:
                        int after = next, first = -1;
                        if (repeated.Max < 0)
                        {
                            // Without an end: the fewer copies must still come, the more may follow.
                            next = Place(null, after, after);
                            _next[next][0] = Copy(next, repeated.Min);
                            for (int i = repeated.Min - 1; i >= 0; i--) next = Copy(next, i);
                            return next;
                        }
                        // With one: the more copies may still come, the more may follow, once none must.
                        for (int i = 0; i < repeated.Max - repeated.Min; i++) next = Place(null, Copy(next, i), after);
                        for (int i = 0; i < repeated.Min; i++) next = Before(repeated.Part, next);
                        return next;

                        int Copy(int then, int allows)
                        {
                            int begin = _next.Count;
                            int start = Before(repeated.Part, then);
                            if (first < 0) first = begin;
                            for (int place = begin; place < _next.Count; place++)
                            {
                                _like[place] = _like[place - begin + first];
                                _allows[place] = _allows[place].Append(allows).ToArray();
                            }
                            Work(_next.Count - begin);
                            return start;
                        }
                    default:   // the rest
                        int rest = Place(AnyCharacter.Of, _next.Count);
                        _rests.Add(rest);
                        return rest;
                }
            }

            private int BeforeRest(Sequence sequence, int from, int next)
            {
                for (int i = sequence.Parts.Length - 1; i >= from; i--) next = Before(sequence.Parts[i], next);
                return next;
            }

            /// <summary>
            /// The place before what is left of alternatives behind <paramref name="from"/> parts. Those that go on with the same
            /// character share its place: a string would stand in as many at once as a list has names.
            /// </summary>
            private int BeforeOneOf(Sequence[] alternatives, int from, int next)
            {
                Work(alternatives.Length);
                var ways = new List<int>();
                foreach (IGrouping<int, Sequence> some in alternatives.GroupBy(one =>
                    from < one.Parts.Length && one.Parts[from] is One { Of: [var only] } && only.From == only.To ? only.From : -1))
                {
                    Sequence[] together = some.ToArray();
                    if (some.Key < 0 || together.Length == 1 || _shared == MostShared)
                    {
                        foreach (Sequence one in together) ways.Add(BeforeRest(one, from, next));
                        continue;
                    }
                    _shared++;
                    int behind = BeforeOneOf(together, from + 1, next);
                    _shared--;
                    ways.Add(Before(together[0].Parts[from], behind));
                }
                return ways.Count == 1 ? ways[0] : Place(null, ways.ToArray());
            }

            private int[][] SortCharacters()
            {
                var sets = new Dictionary<(int From, int To)[], int>(ReferenceEqualityComparer.Instance);
                foreach ((int From, int To)[]? characters in _characters)
                    if (characters != null) sets.TryAdd(characters, sets.Count);
                int[] bounds = sets.Keys.SelectMany(set => set).SelectMany(range => new[] { range.From, range.To + 1 }).Distinct().Order().ToArray();
                var holders = new List<int>[bounds.Length];
                foreach (((int From, int To)[] set, int number) in sets)
                    foreach ((int from, int to) in AllBut(AllBut(set)))
                        for (int i = Array.BinarySearch(bounds, from); bounds[i] <= to; i++)
                        {
                            Work(1);
                            (holders[i] ??= new List<int>()).Add(number);
                        }

                var kinds = new Dictionary<int[], int>(IntArrayComparer.Instance);
                var kindsOf = new List<int>[sets.Count];
                for (int i = 0; i + 1 < bounds.Length; i++)
                {
                    if (holders[i] == null) continue;
                    int[] held = holders[i].ToArray();
                    if (kinds.TryAdd(held, _kinds.Count))
                    {
                        foreach (int set in held) (kindsOf[set] ??= new List<int>()).Add(_kinds.Count);
                        _kinds.Add(new List<(int From, int To)>());
                    }
                    _kinds[kinds[held]].Add((bounds[i], bounds[i + 1] - 1));
                }
                bool[] written = _kinds.Select(kind => Written(kind) is not ("", "")).ToArray();
                int[][] writtenOf = kindsOf.Select(some => some?.Where(kind => written[kind]).ToArray() ?? Array.Empty<int>()).ToArray();
                return _characters.Select(characters => characters == null ? Array.Empty<int>() : writtenOf[sets[characters]]).ToArray();
            }

            /// <summary>The places that no other makes superfluous, in an order of their own.</summary>
            private int[] Needed(List<int> places)
            {
                places.Sort((a, b) => _like[a] != _like[b] ? _like[a].CompareTo(_like[b]) : a.CompareTo(b));
                var needed = new List<int>(places.Count);
                int alike = 0;   // where those like the last one begin
                foreach (int place in places)
                {
                    if (needed.Count > 0 && _like[needed[^1]] != _like[place]) alike = needed.Count;
                    Work(needed.Count - alike);
                    int kept = alike;
                    bool superfluous = false;
                    for (int i = alike; i < needed.Count && !superfluous; i++)
                    {
                        superfluous = AllowsAsMuch(needed[i], place);
                        if (superfluous || !AllowsAsMuch(place, needed[i])) needed[kept++] = needed[i];
                    }
                    if (superfluous) continue;   // (and then it made none of them superfluous: all are still there)
                    needed.RemoveRange(kept, needed.Count - kept);
                    needed.Add(place);
                }
                return needed.ToArray();
            }

            private bool AllowsAsMuch(int place, int other)
            {
                int[] here = _allows[place], there = _allows[other];
                for (int i = 0; i < here.Length; i++)
                    if (here[i] < there[i]) return false;
                return true;
            }

            /// <summary>The state of a string that stands at <paramref name="places"/>; -1 where one of the patterns has no place left.</summary>
            private int State(List<int> places)
            {
                _round++;
                var todo = new Stack<int>(places);
                var here = new List<int>();
                var left = new bool[_starts.Count];
                var done = new bool[_starts.Count];
                while (todo.TryPop(out int place))
                {
                    Work(1);
                    if (_seen[place] == _round) continue;
                    _seen[place] = _round;
                    if (_characters[place] == null && _next[place].Length > 0)
                    {
                        foreach (int next in _next[place]) todo.Push(next);
                        continue;
                    }
                    here.Add(place);
                    left[_pattern[place]] = true;
                    done[_pattern[place]] |= _rests.Contains(place);
                }
                if (Array.IndexOf(left, false) >= 0) return -1;
                here.RemoveAll(place => done[_pattern[place]] && !_rests.Contains(place));
                int[] state = Needed(here);
                if (_numbers.TryAdd(state, _states.Count)) _states.Add(state);
                return _numbers[state];
            }

            public List<(string Name, string Body)> Rules(string name, int most)
            {
                var ways = new List<List<(int Kind, int To)>>();
                var to = new List<int>?[_kinds.Count];
                int alternatives = 0;
                State(_starts);
                for (int state = 0; state < _states.Count; state++)
                {
                    var on = new List<(int Kind, int To)>();
                    ways.Add(on);
                    if (_states[state].All(_rests.Contains)) continue;
                    foreach (int place in _states[state])
                        foreach (int kind in _kindsOf[place]) (to[kind] ??= new List<int>()).Add(_next[place][0]);
                    for (int kind = 0; kind < to.Length; kind++)
                    {
                        if (to[kind] is not { Count: > 0 } next) continue;
                        int number = State(next);
                        next.Clear();
                        if (number >= 0) on.Add((kind, number));
                    }
                    Work(to.Length);
                    if ((alternatives += 1 + on.Count) > most) throw new NotSupportedException("too large");
                }

                // Only the states that the string can still end from.
                var from = new List<int>[_states.Count];
                for (int state = 0; state < _states.Count; state++)
                    foreach ((_, int next) in ways[state]) (from[next] ??= new List<int>()).Add(state);
                var ends = new bool[_states.Count];
                var good = new bool[_states.Count];
                var todo = new Stack<int>();
                for (int state = 0; state < _states.Count; state++)
                {
                    ends[state] = _states[state].Where(place => _next[place].Length == 0 || _rests.Contains(place)).Select(place => _pattern[place]).Distinct().Count() == _starts.Count;
                    if (ends[state]) todo.Push(state);
                }
                while (todo.TryPop(out int state))
                {
                    if (good[state]) continue;
                    good[state] = true;
                    foreach (int before in from[state] ?? new List<int>()) todo.Push(before);
                }
                if (good.Length == 0 || !good[0]) throw new NotSupportedException("no string that JSON can write matches it");

                var rules = new List<(string Name, string Body)>();
                var sets = new Dictionary<int[], (string Itself, string Escaped)>(IntArrayComparer.Instance);
                for (int state = 0; state < _states.Count; state++)
                {
                    if (!good[state]) continue;
                    if (_states[state].All(_rests.Contains))
                    {
                        rules.Add(($"{name}_{state}", "char*"));
                        continue;
                    }
                    var itself = new List<string>();
                    var escaped = new List<string>();
                    foreach (IGrouping<int, int> way in ways[state].Where(way => good[way.To]).GroupBy(way => way.To, way => way.Kind))
                    {
                        int[] kinds = way.ToArray();
                        if (!sets.TryGetValue(kinds, out (string Itself, string Escaped) set))
                        {
                            set = Written(kinds.SelectMany(kind => _kinds[kind]));
                            if (set.Itself.Length > 80)   // (a set of many characters is written once)
                            {
                                rules.Add(($"{name}_set{sets.Count}", set.Itself));
                                set.Itself = $"{name}_set{sets.Count}";
                            }
                            sets.Add(kinds, set);
                        }
                        if (set.Itself.Length > 0) itself.Add($"{set.Itself} {name}_{way.Key}");
                        if (set.Escaped.Length > 0) escaped.Add($"{set.Escaped} {name}_{way.Key}");
                    }
                    if (escaped.Count > 0) itself.Add("\"\\\\\" " + (escaped.Count == 1 ? escaped[0] : "(" + string.Join(" | ", escaped) + ")"));
                    if (ends[state]) itself.Add("\"\"");
                    rules.Add(($"{name}_{state}", string.Join(" | ", itself)));
                }
                return rules;
            }

            /// <summary>The JSON text of one character of <paramref name="set"/> as GBNF classes: of those that stand for themselves,
            /// and of the letters behind the backslash of the others. Either may be empty.</summary>
            private static (string Itself, string Escaped) Written(IEnumerable<(int From, int To)> set)
            {
                (int From, int To)[] others = AllBut(set);
                string itself = string.Concat(AllBut(others.Concat(NotAsItself)).Select(range =>
                    range.From == range.To ? Bound(range.From) : Bound(range.From) + "-" + Bound(range.To)));
                string letters = string.Concat(Escaped.Where(e => !others.Any(range => range.From <= e.Char && e.Char <= range.To)).Select(e => e.Letter));
                return (itself.Length == 0 ? "" : "[" + itself + "]", letters.Length == 0 ? "" : "[" + letters + "]");
            }

            /// <summary>A code point as a GBNF character class writes it.</summary>
            private static string Bound(int c) => c switch
            {
                ']' or '[' or '-' or '^' => "\\" + (char)c,
                > ' ' and <= '~' => ((char)c).ToString(),
                <= 0xFFFF => "\\u" + c.ToString("X4", CultureInfo.InvariantCulture),
                _ => "\\U" + c.ToString("X8", CultureInfo.InvariantCulture),
            };
        }
    }
}
