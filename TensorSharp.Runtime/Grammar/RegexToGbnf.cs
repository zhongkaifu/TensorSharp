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
    /// <c>pattern</c> keywords into a GBNF fragment: the JSON text, without its
    /// quotes, of the strings that the pattern matches.
    /// </summary>
    /// <remarks>
    /// Supported, as ECMA-262 defines them: literals, <c>.</c>, character
    /// classes, the <c>\d \w \s</c> shorthands and their negations, groups,
    /// alternation, and the <c>* + ? {m} {m,} {m,n}</c> quantifiers.
    /// <para>
    /// A pattern may match anywhere in the string, as JSON Schema has it: where
    /// an alternative does not begin with <c>^</c>, or end with <c>$</c>, any
    /// characters may come before, or after, what it matches. They are the
    /// schema grammar's rule <c>char</c>.
    /// </para>
    /// <para>
    /// The pattern speaks of the string and the grammar of its JSON text, where
    /// a quote, a backslash and a line break are written with a backslash.
    /// </para>
    /// <para>
    /// Anything else — backreferences, lookaround, non-greedy quantifiers, named
    /// groups, anchors inside the pattern, unicode property escapes — makes
    /// <see cref="TryConvert"/> return false, and the caller falls back to an
    /// unconstrained string. Producing an approximate grammar would risk
    /// rejecting valid output, which is the one failure mode constrained
    /// decoding must not have.
    /// </para>
    /// </remarks>
    internal static class RegexToGbnf
    {
        /// <summary>
        /// The grammar of <paramref name="pattern"/>; or false, and in
        /// <paramref name="failReason"/> the construct that has none, so the
        /// caller can tell the operator why the pattern is not enforced.
        /// </summary>
        public static bool TryConvert(string pattern, out string gbnf, out string? failReason)
        {
            gbnf = string.Empty;
            failReason = null;
            if (string.IsNullOrEmpty(pattern))
            {
                failReason = "empty pattern";
                return false;
            }
            try
            {
                gbnf = new Parser(pattern).Pattern();
                return true;
            }
            catch (NotSupportedException ex)
            {
                failReason = ex.Message;
                return false;
            }
        }

        /// <summary>Elements of a grammar, and whether they may match no character at all.</summary>
        private readonly record struct Piece(string Text, bool MayBeEmpty);

        private sealed class Parser
        {
            private const int LastCodePoint = 0x10FFFF;

            /// <summary>Groups inside groups, each a call inside a call.</summary>
            private const int DeepestGroup = 100;

            /// <summary>What a JSON string never holds as it is: control characters, the quote and the backslash, and half a
            /// surrogate pair. (Nor DEL, as in the rule <c>char</c>.)</summary>
            private static readonly (int From, int To)[] NotAsItself =
                { (0, 0x1F), ('"', '"'), ('\\', '\\'), (0x7F, 0x7F), (0xD800, 0xDFFF) };

            /// <summary>What it writes with a backslash, and the letter behind it, as a GBNF class has it.</summary>
            private static readonly (char Char, string Letter)[] Escaped =
                { ('"', "\\\""), ('\\', "\\\\"), ('\b', "b"), ('\f', "f"), ('\n', "n"), ('\r', "r"), ('\t', "t") };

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

            public string Pattern()
            {
                var alternatives = new List<string>();
                do
                {
                    string before = Take('^') ? "" : "char* ";
                    string match = Sequence().Text;
                    alternatives.Add(before + match + (Take('$') ? "" : " char*"));
                }
                while (Take('|'));
                if (_i < _s.Length) throw new NotSupportedException(Cur == ')' ? "unbalanced group" : "anchor inside the pattern");
                return alternatives.Count == 1 ? alternatives[0] : "(" + string.Join(" | ", alternatives) + ")";
            }

            private Piece Sequence()
            {
                var sb = new StringBuilder();
                bool mayBeEmpty = true;
                while (_i < _s.Length && Cur is not ('|' or ')' or '^' or '$'))
                {
                    Piece next = Quantified(Atom());
                    if (sb.Length > 0) sb.Append(' ');
                    sb.Append(next.Text);
                    mayBeEmpty &= next.MayBeEmpty;
                }
                return new Piece(sb.Length == 0 ? "\"\"" : sb.ToString(), mayBeEmpty);
            }

            private Piece Atom()
            {
                switch (Cur)
                {
                    case '(':
                        return Group();
                    case '[':
                        return new Piece(OneOf(Class()), false);
                    case '\\':
                        return new Piece(OneOf(Escape()), false);
                    case '.':
                        _i++;
                        return new Piece(OneOf(AllBut(LineEnds)), false);
                    case '*' or '+' or '?' or '{':
                        throw new NotSupportedException("quantifier with no atom");
                    default:
                        int c = Next();
                        return new Piece(OneOf(new[] { (c, c) }), false);
                }
            }

            private Piece Group()
            {
                _i++;
                if (Take('?') && !Take(':')) throw new NotSupportedException("lookaround or named group");
                if (++_depth > DeepestGroup) throw new NotSupportedException("groups nested too deep");
                var alternatives = new List<string>();
                bool mayBeEmpty = false;
                do
                {
                    Piece one = Sequence();
                    alternatives.Add(one.Text);
                    mayBeEmpty |= one.MayBeEmpty;
                }
                while (Take('|'));
                if (!Take(')')) throw new NotSupportedException(_i < _s.Length ? "anchor inside the pattern" : "unbalanced group");
                _depth--;
                return new Piece("(" + string.Join(" | ", alternatives) + ")", mayBeEmpty);
            }

            private Piece Quantified(Piece atom)
            {
                string suffix;
                bool endless = false, mayBeNone = false;
                if (Take('*')) { suffix = "*"; endless = mayBeNone = true; }
                else if (Take('+')) { suffix = "+"; endless = true; }
                else if (Take('?')) { suffix = "?"; mayBeNone = true; }
                else if (Take('{'))
                {
                    int min = Count(), max = min;
                    if (Take(','))
                    {
                        endless = Cur == '}';
                        if (!endless) max = Count();
                    }
                    if (!Take('}')) throw new NotSupportedException("brace that is no quantifier");
                    suffix = endless ? $"{{{min},}}" : $"{{{min},{max}}}";
                    mayBeNone = min == 0;
                }
                else
                {
                    return atom;
                }

                if (Cur == '?')
                    throw new NotSupportedException("non-greedy quantifier");
                // The matcher would go round such a loop without taking a character.
                if (endless && atom.MayBeEmpty)
                    throw new NotSupportedException("endless repetition of what may be empty");
                return new Piece(atom.Text + suffix, mayBeNone || atom.MayBeEmpty);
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
                    case 'u':
                        c = Hex();
                        if (char.IsHighSurrogate((char)c) && Cur == '\\' && At(1) == 'u')
                        {
                            _i += 2;
                            int low = Hex();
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

            private int Hex()
            {
                if (_i + 4 > _s.Length || !_s.AsSpan(_i, 4).ToString().All(char.IsAsciiHexDigit)) throw new NotSupportedException("bad \\u escape");
                int c = int.Parse(_s.AsSpan(_i, 4), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture);
                _i += 4;
                return c;
            }

            /// <summary>The code points outside <paramref name="set"/>.</summary>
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

            /// <summary>The JSON text of one character of <paramref name="set"/>: the character, or a backslash and its letter.</summary>
            private static string OneOf((int From, int To)[] set)
            {
                (int From, int To)[] itself = AllBut(AllBut(set).Concat(NotAsItself));
                string letters = string.Concat(Escaped.Where(e => set.Any(range => range.From <= e.Char && e.Char <= range.To)).Select(e => e.Letter));
                if (itself.Length == 0 && letters.Length == 0) throw new NotSupportedException("character that JSON has no letter for");

                string plain = "[" + string.Concat(itself.Select(range =>
                    range.From == range.To ? Bound(range.From) : Bound(range.From) + "-" + Bound(range.To))) + "]";
                string escaped = "\"\\\\\" [" + letters + "]";
                return letters.Length == 0 ? plain : itself.Length == 0 ? "(" + escaped + ")" : "(" + plain + " | " + escaped + ")";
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
