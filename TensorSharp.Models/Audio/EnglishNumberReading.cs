// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;

namespace TensorSharp.Models.Audio
{
    /// <summary>
    /// A TTS front end for English: numerals and the arithmetic signs between them written out as words, so a speech model
    /// that reads words well and digits poorly says them (LFM3-Omni's TTS says "366 days" as "state-sex days", "42,925" as
    /// "worthy", "37 × 43 = 1591" as noise). Integers with or without thousands separators (42,925 -> forty-two thousand
    /// nine hundred twenty-five; codes, telephone numbers and long runs of digits that are no round number digit by digit), decimals
    /// (3.14 -> three point one four), fractions (3/4 -> three quarters), ordinals (29th -> twenty-ninth), dates (January 21, 2027 ->
    /// January twenty-first, twenty twenty-seven; 2027-01-21), years and decades (in 1999, the 1990s), clock times (3:05 -> three
    /// oh five), scores (3:1 -> three to one), sums of money ($5.50 -> five dollars and fifty cents), ranges (3-5 -> three to five), a leading minus (-5 -> minus
    /// five), percentages (50% -> fifty percent), degrees (18 °C -> eighteen degrees Celsius) and × ÷ = + − between numbers (times,
    /// divided by, equals, plus, minus; - and / where they are signs of a sum: 15 - 7 + 3, 100/4 = 25). A number inside a word (x86, mp3, v2) is left as it is; text without digits is returned as
    /// it is.
    /// </summary>
    public static class EnglishNumberReading
    {
        private static readonly string[] Ones =
        {
            "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
            "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
        };

        private static readonly string[] Tens = { "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety" };

        private static readonly (long Value, string Name)[] Scales =
        {
            (1_000_000_000_000, "trillion"), (1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand"),
        };

        private static readonly string[] MonthNames =
        {
            "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December",
        };

        private const string Month = @"\b(?:January|February|March|April|May|June|July|August|September|October|November|December|(?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.?)";

        // 2027-01-21 and 1/21/2027.
        private static readonly Regex IsoDate = new(@"(?<![\d-])(\d{4})-(0?[1-9]|1[0-2])-(0?[1-9]|[12]\d|3[01])(?![\d-])", RegexOptions.Compiled);
        private static readonly Regex SlashDate = new(@"(?<![\d/])(0?[1-9]|1[0-2])/(0?[1-9]|[12]\d|3[01])/(\d{4})(?![\d/])", RegexOptions.Compiled);
        private static readonly Regex MonthDay = new(@"(?<=" + Month + @"\s(?:\d{1,2}(?:st|nd|rd|th)?\sto\s)?)(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?(?![\w%:/]|[.,]\d)", RegexOptions.Compiled);
        // A year is named by what is before it: a month (and a day), or "in", "since", "from 1939 to"...
        private static readonly Regex Year = new(@"(?<=" + Month + @"(?:\s[a-z-]+,?)?\s|\b(?:[Ii]n|[Ss]ince|[Uu]ntil|[Tt]ill|[Ff]rom|[Dd]uring|[Bb]efore|[Aa]fter|[Aa]round|[Cc]irca|[Yy]ear|[Ee]arly|[Ll]ate|[Mm]id)[\s-])(1[1-9]\d\d|20\d\d)(?:(\s?[-–—]\s?|\sto\s)(1[1-9]\d\d|20\d\d))?(?![\w%:/]|[.,]\d|\s(?!(?:wa|i|ha|hi|thi|it|a|doe)s\b)[a-z]+s\b)", RegexOptions.Compiled);
        private static readonly Regex Decade = new(@"(?<![\w.,])(1[1-9]|20)([1-9]0|00)s\b|(?<=['’]|\b(?:the|his|her|their|my|your|our|mid|early|late)[\s-])()([2-9]0)s\b", RegexOptions.Compiled);
        private static readonly Regex Telephone = new(
            @"(?<![\w-])(?:\+\d{1,3}(?:[-. ]?\d{2,5}){2,5}|(?:1[-. ])?(?:\(\d{3}\)\s?|\d{3}[-. ])\d{3}[-. ]\d{4}|(?<=\b(?:[Cc]all|[Dd]ial|[Pp]hone|[Nn]umber)(?:\sis|:)?\s)\d{3}-\d{4}|(?!\d\d0-\d{3}0)\d{3}-\d{4})(?![\d-])", RegexOptions.Compiled);
        private static readonly Regex Code = new(@"(?<=\b(?:[Nn]umber|[Cc]ode|PIN|ID|[Pp]assword|[Oo]rder|[Ee]xtension|[Zz]ip)(?:\s(?:is|was)|:)?\s)\d{4,}(?![\w%:/]|[.,]\d)(?<!000)|(?<=\b(?:[Cc]all(?:ing)?|[Dd]ial(?:l?ing)?)\s)\d{3}(?![\w%:/-]|[.,]\d)(?<!\b[Cc]all(?:ing)?\s\d\d0)", RegexOptions.Compiled);
        private static readonly Regex Time = new(@"(?<![\w:.])([01]?\d|2[0-4]):([0-5]\d)(?::([0-5]\d))?(?![\d:])(?=(\s?[ap]\.?m\b)?)", RegexOptions.Compiled | RegexOptions.IgnoreCase);
        private static readonly Regex Score = new(@"(?<=\d):(?=\d)", RegexOptions.Compiled);
        private static readonly Regex Money = new(@"(?:\b(US|HK|AU?|CA?|NZ|SG?)(?=\$))?([$€£¥￥])\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:\s?(hundred|thousand|million|billion|trillion)\b|([kKmM]|[mb]n|[bBT])\b)?", RegexOptions.Compiled);
        private static readonly Regex Fraction = new(@"(?<![\w/.,])(\d{1,3} )?(\d{1,3})/(\d{1,3})(?![\w/])", RegexOptions.Compiled);
        private static readonly Regex Dotted = new(@"(?<![\w.,])\d{1,4}(?:\.\d{1,4}){2,}(?![\w])", RegexOptions.Compiled);
        // A unit written behind its number (10am, 5km, 16GB, 4K); a list without spaces (1,2,3).
        private static readonly Regex Attached = new(@"(?<=(?<![\w.,])\d(?:[\d,]*\d)?(?:\.\d+)?)(?=(?:[ap]\.?m|km|m|cm|mm|kg|g|mg|lbs?|oz|ml|[KMGT]B|[kMG]?Hz|k?Wh?|mAh|mph|min|hrs?|h|s|ft|in|[KkMB]|x)\b)|(?<=\d%)(?=\p{L})|(?<=\d,)(?=(?:\d{1,2}|\d{4,})(?!\d))", RegexOptions.Compiled);
        // A dash between two numbers, also behind a unit's sign and before a currency's or a minus; 9 AM - 5 PM, 5km-10km.
        private static readonly Regex Dash = new(@"(?<=\d(?: ?(?:%|°(?: ?[CF])?|[℃℉]|[AaPp]\.?[Mm]\.?))?)[ \t]*[-–—~～][ \t]*(?=[-−–]?[$€£¥￥]?\d)|(?<=\d ?([A-Za-z]{1,4}))[ \t]*[-–—~～][ \t]*(?=\d[\d.,]* ?\1\b)", RegexOptions.Compiled);
        private static readonly Regex Owed = new(@"(?<![\w.,)%])[-−–](?=[$€£¥￥] ?\d)", RegexOptions.Compiled);
        private static readonly Regex Division = new(@"(?<![\d/.,])(\d[\d,]*(?:\.\d+)?)( / |/)(?=(\d[\d,]*(?:\.\d+)?)(?![\d/])((?: ?[-+−×÷*] ?\d[\d,]*(?:\.\d+)?)* ?[=≈])?)", RegexOptions.Compiled);
        // A sign between two numbers (spaces allowed): 2 × 4, 3+8, 10 ÷ 2, 1 = 1, 5 − 3.
        private static readonly Regex Sign = new(@"(?<=\d|\d\))[ \t]*([×xX÷=+−])[ \t]*(?=\(?[-−–]?[$€£¥￥]?\d)", RegexOptions.Compiled);
        private static readonly Regex Degrees = new(@"(?<=\d) ?(?:°(?: ?([CF])\b)?|([℃℉]))(?=(\p{L})?)", RegexOptions.Compiled);
        private static readonly Regex Number = new(
            @"(?<![\w.,])([-−–])?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(st|nd|rd|th)?(%)?(?![\w])", RegexOptions.Compiled);

        /// <summary>The text with its numbers and the signs between them as English words.</summary>
        public static string Read(string text)
        {
            if (string.IsNullOrEmpty(text)) return text ?? string.Empty;
            string t = SpokenNumbers.WithPlainDigits(text);
            if (!t.AsSpan().ContainsAnyInRange('0', '9')) return text;
            t = IsoDate.Replace(t, m => Date(m.Groups[1].Value, m.Groups[2].Value, m.Groups[3].Value));
            t = SlashDate.Replace(t, m => Date(m.Groups[3].Value, m.Groups[1].Value, m.Groups[2].Value));
            t = Telephone.Replace(t, m => string.Join(", ", Regex.Matches(m.Value, @"\d+").Select(g => DigitByDigit(g.Value))));
            t = Code.Replace(t, m => DigitByDigit(m.Value));
            t = Owed.Replace(t, "minus ");
            string sum = t;
            t = Dash.Replace(t, m => SpokenNumbers.IsMinus(sum, m.Index, m.Index + m.Length, out bool same) ? " minus " : same && m.Value == "-" ? "-" : " to ");
            t = Division.Replace(t, m => m.Groups[2].Length > 1 || m.Groups[4].Success && !IsLess(m.Groups[1].Value, m.Groups[3].Value) ? m.Groups[1].Value + " divided by " : m.Value);
            // (Before the numbers beside them are words.)
            t = Sign.Replace(t, m => m.Groups[1].Value switch
            {
                "×" or "x" or "X" => " times ",
                "÷" => " divided by ",
                "=" => " equals ",
                "+" => " plus ",
                _ => " minus ",
            });
            t = MonthDay.Replace(t, m => Ordinal(Cardinal(int.Parse(m.Groups[1].Value))));
            t = Year.Replace(t, m => YearOf(m.Groups[1].Value) + (m.Groups[3].Success ? " to " + YearOf(m.Groups[3].Value) : ""));
            t = Decade.Replace(t, m => m.Groups[2].Value switch
            {
                "" => Plural(m.Groups[4].Value),
                "00" => m.Groups[1].Value == "20" ? "two thousands" : Cardinal(int.Parse(m.Groups[1].Value)) + " hundreds",
                _ => Cardinal(int.Parse(m.Groups[1].Value)) + " " + Plural(m.Groups[2].Value),
            });
            t = Time.Replace(t, ClockTime);
            t = Score.Replace(t, " to ");
            t = Money.Replace(t, SumOfMoney);
            t = Dotted.Replace(t, m => string.Join(" dot ", m.Value.Split('.').Select(part => Cardinal(int.Parse(part)))));
            t = Fraction.Replace(t, PartOf);
            t = Attached.Replace(t, " ");
            t = Degrees.Replace(t, m => (m.Groups[1].Value + m.Groups[2].Value) switch
            {
                "C" or "℃" => " degrees Celsius",
                "F" or "℉" => " degrees Fahrenheit",
                _ => " degrees",
            } + (m.Groups[3].Success ? " " : ""));
            t = Number.Replace(t, m =>
            {
                string digits = m.Groups[2].Value.Replace(",", "");
                var sb = new StringBuilder();
                if (m.Groups[1].Success) sb.Append("minus ");
                bool grouped = digits.Length != m.Groups[2].Length, round = digits.EndsWith("000", StringComparison.Ordinal);
                string whole = digits.Length >= 13 || digits.Length >= 7 && !grouped && !round || digits.Length > 1 && digits[0] == '0' && !m.Groups[3].Success
                    || !long.TryParse(digits, out long value) ? DigitByDigit(digits) : Cardinal(value);
                if (m.Groups[4].Success && !m.Groups[3].Success) whole = Ordinal(whole);
                sb.Append(whole);
                if (m.Groups[3].Success) sb.Append(" point ").Append(DigitByDigit(m.Groups[3].Value));
                if (m.Groups[5].Success) sb.Append(" percent");
                return sb.ToString();
            });
            return Regex.Replace(t, @"[ \t]{2,}", " ");
        }

        private static string Date(string year, string month, string day)
            => MonthNames[int.Parse(month) - 1] + " " + Ordinal(Cardinal(int.Parse(day))) + ", " + YearOf(year);

        /// <summary>1999 -> nineteen ninety-nine, 1905 -> nineteen oh five, 1900 -> nineteen hundred, 2007 -> two thousand seven.</summary>
        private static string YearOf(string year)
        {
            int n = int.Parse(year), century = n / 100, rest = n % 100;
            if (century % 10 == 0 && rest < 10) return Cardinal(n);
            return Cardinal(century) + (rest == 0 ? " hundred" : rest < 10 ? " oh " + Ones[rest] : " " + Cardinal(rest));
        }

        private static string ClockTime(Match m)
        {
            int hour = int.Parse(m.Groups[1].Value), minute = int.Parse(m.Groups[2].Value), second = m.Groups[3].Success ? int.Parse(m.Groups[3].Value) : 0;
            string said = hour is 0 or 24 && minute == 0 ? "midnight" : Cardinal(hour) + (minute == 0 ? m.Groups[4].Success ? "" : hour > 12 ? " hundred hours" : " o'clock"
                : minute < 10 ? " oh " + Ones[minute] : " " + Cardinal(minute));
            if (second > 0) said += " and " + Cardinal(second) + (second == 1 ? " second" : " seconds");
            return m.Groups[4].Success && !char.IsWhiteSpace(m.Groups[4].Value[0]) ? said + " " : said;
        }

        private static string SumOfMoney(Match m)
        {
            string whole = m.Groups[3].Value.Replace(",", ""), part = m.Groups[4].Value;
            string scale = m.Groups[6].Value switch { "" => m.Groups[5].Value, "k" or "K" => "thousand", "m" or "M" or "mn" => "million", "T" => "trillion", _ => "billion" };
            if (whole.Length > 12) return m.Value;
            (string one, string more, string cent, string cents) = m.Groups[2].Value switch
            {
                "$" => ("dollar", "dollars", "cent", "cents"),
                "€" => ("euro", "euros", "cent", "cents"),
                "£" => ("pound", "pounds", "penny", "pence"),
                _ => ("yuan", "yuan", null, null),
            };
            if (m.Groups[1].Success)
            {
                string from = m.Groups[1].Value switch
                {
                    "HK" => "Hong Kong", "A" or "AU" => "Australian", "C" or "CA" => "Canadian", "NZ" => "New Zealand", "S" or "SG" => "Singapore", var us => us,
                };
                (one, more) = (from + " " + one, from + " " + more);
            }
            long units = long.Parse(whole);
            if (scale.Length > 0 || part.Length > 0 && (part.Length != 2 || cent == null))
                return Cardinal(units) + (part.Length > 0 ? " point " + DigitByDigit(part) : "") + (scale.Length > 0 ? " " + scale : "") + " " + more;
            int hundredths = part.Length == 0 ? 0 : int.Parse(part);
            string small = hundredths == 0 ? null : Cardinal(hundredths) + " " + (hundredths == 1 ? cent : cents), large = Cardinal(units) + " " + (units == 1 ? one : more);
            return small == null ? large : units == 0 ? small : large + " and " + small;
        }

        private static bool IsLess(string one, string other)
            => decimal.TryParse(one, NumberStyles.Number, CultureInfo.InvariantCulture, out decimal a) && decimal.TryParse(other, NumberStyles.Number, CultureInfo.InvariantCulture, out decimal b) && a < b;

        /// <summary>1/2 -> one half, 2 3/4 -> two and three quarters, 120/80 -> one hundred twenty over eighty; 24/7 -> twenty-four seven, 9/11, 60/40.</summary>
        private static string PartOf(Match m)
        {
            int part = int.Parse(m.Groups[2].Value), whole = int.Parse(m.Groups[3].Value);
            string before = m.Groups[1].Success ? Cardinal(int.Parse(m.Groups[1].Value)) + (part < whole ? " and " : " ") : "";
            if (part == 0 || part == whole || part + whole == 100 && part > whole || (part, whole) is (24, 7) or (9, 11)) return before + Cardinal(part) + " " + Cardinal(whole);
            if (part > whole) return before + Cardinal(part) + " over " + Cardinal(whole);
            string name = whole switch { 2 => "half", 4 => "quarter", _ => Ordinal(Cardinal(whole)) };
            return before + Cardinal(part) + " " + (part == 1 ? name : name + "s");
        }

        /// <summary>90 -> nineties, 10 -> tens.</summary>
        private static string Plural(string tens) => Cardinal(int.Parse(tens)) is var name && name[^1] == 'y' ? name[..^1] + "ies" : name + "s";

        /// <summary>An integer below 10^13 in words (1,591 -> one thousand five hundred ninety-one).</summary>
        public static string Cardinal(long value)
        {
            if (value < 0) return "minus " + Cardinal(-value);
            if (value < 1000) return BelowThousand((int)value);
            var parts = new StringBuilder();
            long rest = value;
            foreach (var (scale, name) in Scales)
            {
                if (rest < scale) continue;
                if (parts.Length > 0) parts.Append(' ');
                parts.Append(BelowThousand((int)(rest / scale))).Append(' ').Append(name);
                rest %= scale;
            }
            if (rest > 0) parts.Append(' ').Append(BelowThousand((int)rest));
            return parts.ToString();
        }

        private static string BelowThousand(int n)
        {
            if (n < 20) return Ones[n];
            if (n < 100) return Tens[n / 10] + (n % 10 == 0 ? "" : "-" + Ones[n % 10]);
            return Ones[n / 100] + " hundred" + (n % 100 == 0 ? "" : " " + BelowThousand(n % 100));
        }

        private static string DigitByDigit(string digits)
        {
            var sb = new StringBuilder();
            foreach (char c in digits)
            {
                if (c < '0' || c > '9') continue;
                if (sb.Length > 0) sb.Append(' ');
                sb.Append(Ones[c - '0']);
            }
            return sb.ToString();
        }

        /// <summary>The ordinal of a cardinal's words (twenty-nine -> twenty-ninth, one hundred -> one hundredth).</summary>
        private static string Ordinal(string cardinal)
        {
            int cut = Math.Max(cardinal.LastIndexOf(' '), cardinal.LastIndexOf('-')) + 1;
            string head = cardinal.Substring(0, cut), last = cardinal.Substring(cut);
            string ordinal = last switch
            {
                "one" => "first", "two" => "second", "three" => "third", "five" => "fifth", "eight" => "eighth",
                "nine" => "ninth", "twelve" => "twelfth",
                _ when last.EndsWith("y", StringComparison.Ordinal) => last.Substring(0, last.Length - 1) + "ieth",
                _ => last + "th",
            };
            return head + ordinal;
        }
    }
}
