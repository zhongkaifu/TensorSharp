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
using System.Text;
using System.Text.RegularExpressions;

namespace TensorSharp.Models.Audio
{
    /// <summary>
    /// The numbers of a text put into words while it is still being written, for a voice that says words well and loses its way
    /// after digits: each as the words around it are read, in Mandarin (<see cref="ChineseNumberReading"/>) or in English
    /// (<see cref="EnglishNumberReading"/>): "你可以说 I have 3 apples，一共3个。" In other languages they stay digits. One of these reads one text.
    /// </summary>
    public sealed class SpokenNumbers
    {
        /// <summary>How the letters around a number are read.</summary>
        private enum Tongue { None, Chinese, English, Other }

        /// <summary>What a number may have between its digits (1,234.5; 3:30; 2027-01-21; 2027年1月; 3到5), those with spaces around them, too, and what is
        /// written directly before it.</summary>
        private const string Joints = "-/.,:：~～—–−年月到至", LooseJoints = "-/~～—–−年月到至", Heads = "$€£¥￥-−–—~～'’+";

        /// <summary>What may come between a number and what decides how it is read: its unit, the next number.</summary>
        private const string Tails = LooseJoints + " \t%％°℃℉×÷=+≈≠≤≥()$€£¥￥";

        /// <summary>The symbols of units, which every language writes with the same letters: they do not tell which one a number is in.</summary>
        private static readonly Regex Unit = new(@"\G ?(?:°[CF]|km/h|[kcm]?m|[kmμ]?g|m?[lL]|[KMGT]i?B|[kMG]?Hz|k?Wh?|mAh|[VAK]|m?s|h|min)(?:/(?:s|h|min))?(?![A-Za-z])", RegexOptions.Compiled);

        private const string Stops = "，。！？；、：:;!?,.\n（）()“”\"「」《》";

        /// <summary>How much before a number says what kind of number it is ("第", "January", "order number is"), and how much which language it is in.</summary>
        private const int Context = 48, Words = 200;

        /// <summary>How far behind a number without words before it some are looked for: the first of a count ("1, 2, 3...") does not wait for its end.</summary>
        private const int Ahead = 12, AheadWhereLikely = 3;

        private readonly string _language;

        /// <summary>What has been read: a text is read again whenever more of it has been written.</summary>
        private readonly Dictionary<(Tongue Tongue, bool Another, string Text), string> _read = new();

        /// <param name="language">The language the text is likely to be in, or null. A number without words around it is read in it; one among Latin
        /// letters in English, unless this is another language that is written with them, or the words are in one.</param>
        public SpokenNumbers(string language)
        {
            int dash = language?.IndexOf('-') ?? -1;
            _language = (dash > 0 ? language[..dash] : language)?.Trim().ToLowerInvariant();
        }

        public string Read(string text, bool final) => Read(text, final, out _);

        /// <summary>
        /// <paramref name="text"/> with its numbers in words. Without <paramref name="final"/> more of it is to come: what that could still change
        /// ("15" before "15,696") is held back with all that follows, so the result only ever grows.
        /// </summary>
        /// <param name="holds">A number is held back.</param>
        public string Read(string text, bool final, out bool holds)
        {
            holds = false;
            if (string.IsNullOrEmpty(text)) return text ?? "";
            text = text.Replace('\t', ' ');
            List<(int From, int To)> numbers = Numbers(text);
            // (A sign that a number may follow is read with that; "!=" is one sign.)
            int end = text.Length;
            if (!final)
            {
                int least = numbers.Count == 0 ? 0 : numbers[^1].To;
                while (end > least && (IsHead(text, end - 1) || text[end - 1] == '!')) end--;
                if (end == text.Length || text[end] == '$') end -= Country(text, least, end);
            }
            if (numbers.Count == 0) return text[..end];
            int settled = !final && IsOpen(text.AsSpan(numbers[^1].To)) ? numbers.Count - 1 : numbers.Count;
            holds = settled < numbers.Count;
            var said = new StringBuilder(text.Length + 32).Append(text, 0, Head(text, 0, numbers[0].From));
            for (int i = 0; i < settled; i++)
            {
                if (TongueOf(text, numbers[i], final) is not { } tongue)
                {
                    holds = true;
                    break;
                }
                int from = Head(text, i == 0 ? 0 : numbers[i - 1].To, numbers[i].From);
                int to = i + 1 < numbers.Count ? Head(text, numbers[i].To, numbers[i + 1].From) : end;
                string reading = Reading(text, from, to, i + 1 < numbers.Count, tongue);
                // (2h30m)
                if (tongue == Tongue.English && reading.Length > 0 && char.IsLetter(reading[0]) && said.Length > 0 && IsLatin(said[^1])) said.Append(' ');
                said.Append(reading);
            }
            return said.ToString();
        }

        /// <summary>The text's numbers, one that is made of several (a date, a range) as a whole: from the first digit to behind the last.</summary>
        private static List<(int From, int To)> Numbers(string text)
        {
            var numbers = new List<(int From, int To)>();
            for (int at = 0; at < text.Length;)
            {
                if (!IsDigit(text[at]))
                {
                    at++;
                    continue;
                }
                int from = at;
                while (at < text.Length && IsDigit(text[at])) at++;
                if (numbers.Count > 0 && AreJoined(text.AsSpan(numbers[^1].To, from - numbers[^1].To))) numbers[^1] = (numbers[^1].From, at);
                else numbers.Add((from, at));
            }
            return numbers;
        }

        private static bool AreJoined(ReadOnlySpan<char> between)
        {
            ReadOnlySpan<char> joint = between.Trim(' ');
            // -5 ~ -2
            if (joint.Length > 1 && joint[^1] is '-' or '−' or '–') joint = joint[..^1].TrimEnd(' ');
            return joint.Length == 0 ? between.Length == 1 : joint.Length == 1 && (between.Length == 1 ? Joints : LooseJoints).Contains(joint[0]);
        }

        private static int Head(string text, int from, int number)
        {
            while (number > from && IsHead(text, number - 1)) number--;
            return text[number] == '$' ? number - Country(text, from, number) : number;
        }

        /// <summary>How many letters before <paramref name="end"/> may say whose dollars follow: US$5, HK$20.</summary>
        private static int Country(string text, int from, int end)
        {
            int at = end;
            while (at > from && char.IsAsciiLetterUpper(text[at - 1])) at--;
            return end - at <= 2 && (at == 0 || !char.IsLetterOrDigit(text[at - 1]) && text[at - 1] != '°') ? end - at : 0;
        }

        /// <summary>What stands at <paramref name="at"/> belongs to the number behind it. (The plus of a sum is read with the number before it.)</summary>
        private static bool IsHead(string text, int at) => text[at] switch
        {
            '+' => text.AsSpan(0, at).TrimEnd(' ') is not [.., (>= '0' and <= '9') or ')' or '%' or '°'],
            ' ' => at > 0 && "$€£¥￥-−–—~～".Contains(text[at - 1]),
            char c => Heads.Contains(c),
        };

        /// <summary>What follows a number so far does not settle yet how it is read: more digits may come, a unit, "million", "p.m.".</summary>
        private static bool IsOpen(ReadOnlySpan<char> rest)
        {
            int at = 0;
            for (; at < rest.Length && (Tails + ",.:：").Contains(rest[at]); at++)
                if (",.:：".Contains(rest[at]) && at + 1 < rest.Length) return false;
            if (at == rest.Length) return true;
            ReadOnlySpan<char> word = rest[at..];
            if (!char.IsLetter(word[0])) return false;
            if (!IsLatin(word[0])) return word.Length < 2;
            // (... and the letters before its dollars: 2x US$20.)
            if (word[0] is ('x' or 'X') && word[1..].Trim(" (" + Heads) is { Length: <= 2 } country && !country.ContainsAnyExceptInRange('A', 'Z')) return true;
            foreach (char c in word)
                if (!IsLatin(c) && c is not ('.' or '/' or '%' or '\'' or '’' or '$')) return false;
            return true;
        }

        /// <summary>
        /// Whose number it is: that of the words beside it, up to a mark; Chinese where one of them is. One by itself goes with the words before that, else with
        /// those close behind it, else with the language the text is likely to be in. Null: the text so far does not tell.
        /// </summary>
        private Tongue? TongueOf(string text, (int From, int To) number, bool final)
        {
            Tongue before = Tongue.None, behind = Tongue.None;
            int word = number.From - 1, rest = number.To + Unit.Match(text, number.To).Length;
            bool letters = rest > number.To;      // some that do not tell
            // A number in a word (MP3, GPT-4) is read as what is before that: "播放MP3。"
            while (word >= 0 && (IsLatin(text[word]) || text[word] == '-')) word--;
            for (int at = number.From - 1; at >= 0 && before == Tongue.None && !IsDigit(text[at]) && !Stops.Contains(text[at]); at--)
                if (!SkipTag(text, ref at, -1) && !SkipUnit(ref at) && !IsTimes(text, at) && !IsName(at)) before = TongueOf(text[at]);
            for (; before == Tongue.English && word >= 0 && word < number.From - 1 && !IsDigit(text[word]) && !Stops.Contains(text[word]); word--)
                if (!SkipTag(text, ref word, -1) && TongueOf(text[word]) is var said && said != Tongue.None)
                {
                    before = said;
                    break;
                }
            bool ended = false, unit = false;
            for (int at = rest; !ended && behind == Tongue.None; at++)
            {
                if (at == text.Length && !final) return null;
                ended = at == text.Length || IsDigit(text[at]) || Stops.Contains(text[at]);
                // (These stand behind the numbers of a Japanese text, too.)
                if (!ended && text[at] is ('年' or '月' or '日')) unit = true;
                else if (!ended && !SkipTag(text, ref at, 1) && !IsTimes(text, at) && !IsName(at)) behind = TongueOf(text[at]);
            }
            if (behind == Tongue.None && unit) behind = Tongue.Chinese;
            if (before == Tongue.None && behind == Tongue.None)
            {
                for (int at = number.From - 1; at >= 0 && before == Tongue.None; at--)
                    if (!SkipTag(text, ref at, -1) && !SkipUnit(ref at) && !IsTimes(text, at) && !IsName(at)) before = TongueOf(text[at]);
                int last = number.To + (_language == null ? Ahead : AheadWhereLikely);
                for (int at = rest; at < Math.Min(text.Length, last) && before == Tongue.None && behind == Tongue.None; at++)
                {
                    // (A word may begin there; before another digit the x would be no letter.)
                    if (!final && IsLatin(text[at]) && text.AsSpan(at + 1).Trim(" (").IsEmpty) return null;
                    if (!SkipTag(text, ref at, 1) && !IsTimes(text, at) && !IsName(at)) behind = TongueOf(text[at]);
                }
                if (before == Tongue.None && behind == Tongue.None && !final && text.Length < last) return null;
            }

            if (before == Tongue.None && behind == Tongue.None)
                return _language switch { null or "" when letters => Tongue.English, null or "" or "zh" => Tongue.Chinese, "en" => Tongue.English, _ => Tongue.Other };
            if (before == Tongue.Other || behind == Tongue.Other) return Tongue.Other;
            if (before == Tongue.Chinese || behind == Tongue.Chinese)
                return _language is "ja" or "ko" || text.AsSpan(0, number.From).ContainsAnyInRange('\u3040', '\u30FF') ? Tongue.Other : Tongue.Chinese;
            int from = number.From, to = rest;
            while (from > 0 && number.From - from < Words && (!char.IsLetter(text[from - 1]) || IsLatin(text[from - 1]))) from--;
            if (behind == Tongue.English)
            {
                while (!IsLatin(text[to])) to++;
                while (to < text.Length && IsLatin(text[to])) to++;
                // (The word that decides may go on.)
                if (to == text.Length && !final) return null;
            }
            string words = text[from..to];
            return SpokenLanguage.IsAnother(words) || _language is ("de" or "fr" or "es" or "it" or "pt") && SpokenLanguage.Of(words) != "en" ? Tongue.Other : Tongue.English;

            // (The km of "5 km, 10 km".)
            bool SkipUnit(ref int at)
            {
                const int Longest = 7;
                if (!IsLatin(text[at])) return false;
                int from = at;
                while (from > 0 && at - from < Longest && !IsDigit(text[from - 1])) from--;
                if (from == 0 || !IsDigit(text[from - 1]) || from + Unit.Match(text, from).Length != at + 1) return false;
                at = from;
                return letters = true;
            }

            // (x = 5)
            bool IsName(int at)
            {
                bool Is(int beside) => beside >= 0 && beside < text.Length && (IsLatin(text[beside]) || IsDigit(text[beside]) || text[beside] is '\'' or '’');
                bool isName = IsLatin(text[at]) && !Is(at - 1) && !Is(at + 1);
                letters |= isName;
                return isName;
            }
        }

        /// <summary>Go on behind a tag (<c>&lt;strong&gt;</c>, <c>[laughter]</c>), whose letters nobody says.</summary>
        private static bool SkipTag(string text, ref int at, int step)
        {
            const int Longest = 20;
            if (step > 0 ? text[at] is not ('<' or '[') : text[at] is not ('>' or ']')) return false;
            char other = text[at] switch { '<' => '>', '[' => ']', '>' => '<', _ => '[' };
            for (int i = at + step, n = 0; i >= 0 && i < text.Length && n < Longest; i += step, n++)
            {
                if (text[i] != other) continue;
                at = i;
                return true;
            }
            return false;
        }

        /// <summary>The x of "3 x 4".</summary>
        private static bool IsTimes(string text, int at)
        {
            if (text[at] is not ('x' or 'X')) return false;
            int before = at - 1, behind = at + 1;
            while (before >= 0 && text[before] == ' ') before--;
            while (behind < text.Length && text[behind] is (' ' or '(')) behind++;
            return before >= 0 && IsDigit(text[before]) && behind < text.Length && IsDigit(text[behind]);
        }

        private static Tongue TongueOf(char c)
        {
            if (!char.IsLetter(c)) return Tongue.None;
            if (IsLatin(c)) return Tongue.English;
            return c is >= '\u4E00' and <= '\u9FFF' or >= '\u3400' and <= '\u4DBF' ? Tongue.Chinese : Tongue.Other;
        }

        private static bool IsLatin(char c) => c < 0x250 && char.IsLetter(c);

        private static bool IsDigit(char c) => char.IsDigit(c);

        /// <summary>
        /// Whether a dash between two numbers (<paramref name="from"/> to <paramref name="to"/>, with the spaces around it) is a minus: in a sum, which has an equals sign behind
        /// it or another sign beside it (12-5=7, 15 - 7 + 3), and where spaces stand around it and the second number is not the larger one (12 - 5). Else it joins
        /// the ends of a range (3-5, 3 - 5 days, 10:00 - 11:30).
        /// </summary>
        /// <param name="same">It is the same number twice: fifty-fifty.</param>
        internal static bool IsMinus(string text, int from, int to, out bool same)
        {
            const string Signs = "+−×÷*";
            int end = from, other = to;
            while (!IsDigit(text[end - 1])) end--;
            while (!IsDigit(text[other])) other++;
            int start = end, last = other;
            while (start > 0 && IsPart(text[start - 1])) start--;
            while (last < text.Length && IsPart(text[last])) last++;
            string one = text[start..end].TrimStart('.', ',', ':'), two = text[other..last].TrimEnd('.', ',', ':');
            same = one == two;
            // (9:30 - 11, 9 AM - 5 PM)
            if (one.Contains(':') || two.Contains(':') || text.AsSpan(end, from - end).TrimStart(' ') is [('a' or 'A' or 'p' or 'P'), ..]) return false;
            if (text.AsSpan(from, to - from).Contains('−') && end == from) return true;
            for (int at = last; (at = Next(at)) < text.Length;)
            {
                char sign = text[at];
                if (sign is '=' or '≈' or '≠') return true;
                if (!Signs.Contains(sign) && sign is not ('-' or '/' or 'x' or 'X') || (at = Next(at + 1)) == text.Length || !IsDigit(text[at])) break;
                if (Signs.Contains(sign)) return true;
                while (at < text.Length && IsPart(text[at])) at++;
            }
            int before = start - 1;
            while (before > 0 && text[before] == ' ') before--;
            if (before > 0 && Signs.Contains(text[before]) && text.AsSpan(0, before).TrimEnd(' ') is { Length: > 0 } left && (IsDigit(left[^1]) || left[^1] == ')')) return true;
            return text[from] is ' ' or '\t' && text[to - 1] is ' ' or '\t' && text.AsSpan(from, to - from).Contains('-')
                && Value(one, start > 0 && IsBelow(text[start - 1]) && (start == 1 || !IsDigit(text[start - 2]))) >= Value(two, other > to && IsBelow(text[other - 1]));

            static bool IsPart(char c) => IsDigit(c) || c is '.' or ',' or ':';
            int Next(int at)
            {
                while (at < text.Length && text[at] is ' ' or '\t') at++;
                return at;
            }
            static bool IsBelow(char sign) => sign is '-' or '−' or '–';
            static decimal Value(string number, bool below) => decimal.TryParse(number, NumberStyles.Number, CultureInfo.InvariantCulture, out decimal value) ? below ? -value : value : 0;
        }

        /// <summary><paramref name="text"/> with the decimal digits of every script (１, ٣) as 0 to 9.</summary>
        internal static string WithPlainDigits(string text)
            => text.Any(c => c > '9' && char.IsDigit(c)) ? string.Create(text.Length, text, static (plain, from) =>
            {
                for (int i = 0; i < plain.Length; i++) plain[i] = char.IsDigit(from[i]) ? (char)('0' + CharUnicodeInfo.GetDecimalDigitValue(from[i])) : from[i];
            }) : text;

        /// <summary>One number with the text behind it; <paramref name="another"/>: another follows, with no more than its own sign before it ("3 x " is "three times " before
        /// that).</summary>
        private string Reading(string text, int from, int to, bool another, Tongue tongue)
        {
            if (tongue == Tongue.Other) return text[from..to];
            string context = text[Math.Max(0, from - Context)..from], whole = InWords(context + text[from..to], another), before = InWords(context, true);
            // (A sign that has become a word may have taken the space before it.)
            if (!whole.StartsWith(before, StringComparison.Ordinal)) before = before.TrimEnd(' ');
            return whole.StartsWith(before, StringComparison.Ordinal) ? whole[before.Length..] : InWords(text[from..to], another);

            string InWords(string part, bool digitFollows)
            {
                if (!_read.TryGetValue((tongue, digitFollows, part), out string words)) _read[(tongue, digitFollows, part)] = words = Translate(part, digitFollows);
                return words;
            }

            string Translate(string part, bool digitFollows)
            {
                digitFollows &= part.AsSpan().TrimEnd(" (") is { Length: > 0 } sign && "xX×÷=+−≈≠≤≥".Contains(sign[^1]);
                string read = tongue == Tongue.Chinese ? ChineseNumberReading.Read(digitFollows ? part + "0" : part) : EnglishNumberReading.Read(digitFollows ? part + "0" : part);
                if (!digitFollows) return read;
                foreach (string zero in new[] { "零", "zero", "0" })
                    if (read.EndsWith(zero, StringComparison.Ordinal)) return read[..^zero.Length];
                return read;
            }
        }
    }
}
