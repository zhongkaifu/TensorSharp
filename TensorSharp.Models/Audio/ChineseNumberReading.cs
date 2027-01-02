// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;

namespace TensorSharp.Models.Audio
{
    /// <summary>
    /// A TTS front end for Chinese: the Arabic numerals of a text written out as Mandarin reads them, so a speech model that
    /// reads Chinese characters well and digits poorly (LFM3-Omni reads "2024年10月1日" and "199元" as noise) says them.
    /// Dates (2024-10-01, 2024年10月1日: the year digit by digit; 5000年的历史: 五千年), clock times (3:30 -> 三点三十分), scores (3:1 -> 三比一), percentages
    /// (百分之五十), fractions (1/3 -> 三分之一), currency signs (¥ $ € £), decimals (三点一四), thousands separators, ranges
    /// (1-5 -> 一到五), "2" before a measure word (两个; 第2个 stays 第二个), plain integers (一万零五; codes, telephone numbers and runs of
    /// 10 digits or more digit by digit, unless their thousands are marked or they are round), degrees, a leading minus and the arithmetic signs (25 × 3 = 75 -> 二十五乘三等于七十五;
    /// 1+1 -> 一加一; 15 - 7 + 3 -> 十五减七加三, 100/4 -> 一百除以四). Text without digits or signs is returned as it is.
    /// </summary>
    public static class ChineseNumberReading
    {
        private static readonly string[] Digits = { "零", "一", "二", "三", "四", "五", "六", "七", "八", "九" };

        /// <summary>Before these 2 is 两: measure words, units and powers of ten. (2年级, 2次方 and 2分之1 have 二.)</summary>
        private static readonly Regex Measure = new(@"\G(?:[个只位本件条张天杯种份双台辆块人家点岁周名样句步页层门所座节套颗小公倍千万亿元毛角米厘毫升克斤吨尺寸秒口部款项轮场段篇封组队对批圈片粒勺碗盘瓶盒包袋箱顿道棵朵匹头根支把副幅架艘栋间处边侧端遍趟]|年(?!级)|次(?![方函])|分(?!之))", RegexOptions.Compiled);

        private static readonly Regex Date = new(@"(?<!\d)(\d{4})[ \t]*[-/.年][ \t]*(\d{1,2})[ \t]*[-/.月][ \t]*(\d{1,2})(?!\d)[ \t]*日?", RegexOptions.Compiled);
        private static readonly Regex Year = new(@"(?<!\d)(\d{4})(?=[ \t]*(?:[到至][ \t]*\d{4}[ \t]*)?年)", RegexOptions.Compiled);
        // Years that are counted, not named: 5000年的历史, 已有2000年, 近1000年来. (经历了1900年, 还有2000年的奥运会, 到2300年, 附近1900年建的教堂 and 公元前2500年 are names, and what may be one is read as one.)
        private static readonly Regex CountedYears = new(@"(?<!\d)(?:(?<!(?:[公西]元前?|[公西佛]历)[ \t]*)(?:(?<!到[ \t]*)2[2-9]|[3-9]\d)00|(?<=(?:已有|拥有|具有|约有|有着|(?<![附临邻])近|每|长达|整整|历时|过去的?|距今(?:大?约|已有?|有)?)[ \t]*)\d\d00)(?=[ \t]*(?:[到至][ \t]*\d{4}[ \t]*)?年(?![ \t]*\d))", RegexOptions.Compiled);
        private static readonly Regex Born = new(@"(?<!\d)([015-9][05])(?=后)", RegexOptions.Compiled);
        private static readonly Regex Telephone = new(@"(?<![\d-])(?:\+\d{1,3}(?:[- ]?\d{2,5}){2,5}|\d{3,4}-\d{7,8}|0\d{2,3} \d{7,8}|\d{3}[- ]\d{3,4}[- ]\d{4})(?![\d-])", RegexOptions.Compiled);
        // What names a thing: 订单号是1806, 验证码：384756 (5月1号1000人 does not).
        private static readonly Regex Code = new(@"(?<=(?<!\d\s*)[号码话](?:[是为:：]|\s)*)\d{4,}(?![\d.,，]*\d)", RegexOptions.Compiled);
        // 拨打12345, 打110 (not 打100分).
        private static readonly Regex Dialled = new(@"(?<=(?:拨打?|热线|呼叫)(?:电话|号码)?(?:[是为:：]|\s)*)\d{3,5}(?![\d.,，]*\d|\s*[个次元块人分])|(?<=[打叫]\s*)1\d\d(?![\d.,，]*\d|\s*[个次元块人分下])", RegexOptions.Compiled);
        private static readonly Regex Time = new(@"(?<![\d.:：])([01]?\d|2[0-4])[:：]([0-5]\d)(?:[:：]([0-5]\d))?(?![\d.:：])", RegexOptions.Compiled);
        private static readonly Regex Score = new(@"(?<=\d)[ \t]*[:：][ \t]*(?=\d)", RegexOptions.Compiled);
        private static readonly Regex Fraction = new(@"(?<![\d/.])(\d{1,4}) ?/ ?(\d{1,4})(?![\d/]|\.\d)(?=([ \t]*[=≈])?)", RegexOptions.Compiled);
        private static readonly Regex Percent = new(@"(\d+(?:\.\d+)?)[ \t]*[%％]", RegexOptions.Compiled);
        private static readonly Regex Currency = new(@"(US|HK)?([¥￥$€£])[ \t]*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)[ \t]*([百千万亿]*)", RegexOptions.Compiled);
        private static readonly Regex Grouped = new(@"(?<![\d.])\d{1,3}(?:,\d{3})+(?![\d,])", RegexOptions.Compiled);
        // A dash between two numbers, also behind a unit (10%, 3月, 5km-10km) and before a currency's sign or a minus. Words that say where something is end in no unit: 降到-5度.
        private static readonly Regex Dash = new(@"(?<=\d(?:[ \t]*(?:[%％]|°[CF]?|[℃℉])|[\u4E00-\u9FFF]{1,3}(?<![是为到至约于温达从在低高有了降升]))?)[ \t]*[-−~～—–][ \t]*(?=[-−–]?(?:US|HK)?[¥￥$€£]?\d)|(?<=\d ?([A-Za-z]{1,4}))[ \t]*[-−~～—–][ \t]*(?=\d[\d.,]* ?\1(?![A-Za-z]))", RegexOptions.Compiled);
        private static readonly Regex Decimal = new(@"(?<![\d.])(\d+)\.(\d+)(?![\d.])", RegexOptions.Compiled);
        private static readonly Regex Integer = new(@"\d+", RegexOptions.Compiled);
        private static readonly Regex Dots = new(@"(?<=\d)\.(?=\d)", RegexOptions.Compiled);
        private static readonly Regex Times = new(@"(?<=\d)[ \t]*[xX][ \t]*(?=\d)", RegexOptions.Compiled);
        private static readonly Regex Below = new(@"(?<=^|[\s，。、；：:（(=是为到至约于温达从在低高有了])[-−–](?=[¥￥$€£]?\d)|(?<=[\u4E00-\u9FFF])[-−–](?=\d+(?:\.\d+)?(?:[ \t]*[到至][ \t]*[-−–]?\d+(?:\.\d+)?)?[ \t]*(?:[°℃℉度]|摄氏|华氏))", RegexOptions.Compiled);

        /// <summary><paramref name="text"/> with its numerals read out in Chinese (full-width digits included).</summary>
        public static string Read(string text)
        {
            if (string.IsNullOrEmpty(text)) return text ?? string.Empty;
            string t = SpokenNumbers.WithPlainDigits(text).Replace('．', '.');
            if (!t.AsSpan().ContainsAnyInRange('0', '9')) return t.IndexOfAny(Signs) < 0 ? text : ReadSigns(t);
            // (One that would be taken for an account's keeps them for now.)
            t = Grouped.Replace(t, m => m.Value.Replace(",", "") is { Length: < 10 } digits ? digits : m.Value);
            t = Date.Replace(t, m => DigitByDigit(m.Groups[1].Value) + "年" + Number(int.Parse(m.Groups[2].Value).ToString()) + "月" +
                Number(int.Parse(m.Groups[3].Value).ToString()) + "日");
            t = Telephone.Replace(t, m => string.Join("，", Regex.Matches(m.Value, @"\d+").Select(g => DigitByDigit(g.Value))));
            string sum = t;
            t = Dash.Replace(t, m => SpokenNumbers.IsMinus(sum, m.Index, m.Index + m.Length, out _) ? "减" : "到");
            t = Below.Replace(t, "负");
            t = CountedYears.Replace(t, m => Number(m.Value));
            t = Year.Replace(t, m => DigitByDigit(m.Groups[1].Value));
            t = Born.Replace(t, m => DigitByDigit(m.Value));
            t = Code.Replace(t, m => DigitByDigit(m.Value));
            t = Dialled.Replace(t, m => DigitByDigit(m.Value));
            t = Time.Replace(t, m =>
            {
                int hour = int.Parse(m.Groups[1].Value), minute = int.Parse(m.Groups[2].Value);
                string s = (hour == 2 ? "两" : Number(hour.ToString())) + "点" + (minute == 0 ? "" : (minute < 10 ? "零" : "") + Number(minute.ToString()) + "分");
                if (m.Groups[3].Success && int.Parse(m.Groups[3].Value) is int second and > 0) s += Number(second.ToString()) + "秒";
                return s;
            });
            t = Score.Replace(t, "比");
            t = Percent.Replace(t, m => "百分之" + Value(m.Groups[1].Value));
            t = Fraction.Replace(t, m => int.Parse(m.Groups[1].Value) is var part && int.Parse(m.Groups[2].Value) is var whole && part > 0 && part < whole
                ? Number(whole.ToString()) + "分之" + Number(part.ToString())
                : m.Groups[3].Success || whole > 1 && part % whole == 0 && part != whole ? m.Groups[1].Value + "除以" + m.Groups[2].Value : m.Value);
            t = Currency.Replace(t, m => (m.Groups[3].Value == "2" ? "两" : Value(m.Groups[3].Value)) + m.Groups[4].Value + m.Groups[2].Value switch
            {
                "$" => m.Groups[1].Value == "HK" ? "港元" : "美元",
                "€" => "欧元",
                "£" => "英镑",
                _ => "元",
            });
            t = Plus.Replace(t, "加");
            t = Times.Replace(t, "乘");
            t = Degrees.Replace(t, m => m.Value.Trim() switch { "°C" or "℃" => "摄氏度", "°F" or "℉" => "华氏度", _ => "度" });
            t = Grouped.Replace(t, m => Value(m.Value));
            t = Decimal.Replace(t, m => Number(m.Groups[1].Value) + "点" + DigitByDigit(m.Groups[2].Value));
            t = Dots.Replace(t, "点");
            t = Integer.Replace(t, m =>
            {
                int after = m.Index + m.Length;
                bool ordinal = m.Index > 0 && t[m.Index - 1] == '第';
                if (m.Value == "2" && !ordinal && Measure.IsMatch(t, after)) return "两";
                return Number(m.Value);
            });
            return ReadSigns(t);
        }

        private static readonly char[] Signs = { '=', '×', '÷', '≈', '≠', '≤', '≥' };
        private static readonly Regex Degrees = new(@"(?<=\d) ?(?:°[CF]?|[℃℉])", RegexOptions.Compiled);
        private static readonly Regex Plus = new(@"(?<=\d)[ \t]*\+[ \t]*(?=\d)", RegexOptions.Compiled);

        /// <summary>Arithmetic signs as Mandarin reads them (× 乘, ÷ 除以, = 等于, ≈ 约等于, != and ≠ 不等于, ≤ ≥).</summary>
        private static string ReadSigns(string t)
        {
            if (t.IndexOfAny(Signs) < 0) return t;
            return t.Replace("!=", "不等于").Replace("==", "等于").Replace("≠", "不等于").Replace("≈", "约等于").Replace("≤", "小于等于")
                .Replace("≥", "大于等于").Replace("×", "乘").Replace("÷", "除以").Replace("=", "等于");
        }

        /// <summary>A decimal or an integer as Mandarin reads it.</summary>
        private static string Value(string s)
        {
            if (s.Contains(',')) return s.Replace(",", "") is { Length: <= 16 } digits ? Amount(long.Parse(digits)) : DigitByDigit(s.Replace(",", ""));
            int dot = s.IndexOf('.');
            return dot < 0 ? Number(s) : Number(s.Substring(0, dot)) + "点" + DigitByDigit(s.Substring(dot + 1));
        }

        private static string DigitByDigit(string s)
        {
            var sb = new StringBuilder(s.Length);
            foreach (char c in s) sb.Append(Digits[c - '0']);
            return sb.ToString();
        }

        /// <summary>An integer as Mandarin reads it: 10 -> 十, 110 -> 一百一十, 1005 -> 一千零五, 100010000 -> 一亿零一万; a code
        /// (a leading zero) or a run of 10 digits or more that is no round number (a phone number, an account) digit by digit.</summary>
        public static string Number(string s)
            => s.Length > 1 && s[0] == '0' || s.Length >= 10 && (s.Length > 16 || !s.EndsWith("000", StringComparison.Ordinal)) ? DigitByDigit(s) : Amount(long.Parse(s));

        private static string Amount(long n)
        {
            if (n == 0) return Digits[0];
            var sb = new StringBuilder();
            bool started = false, zero = false;
            void Group(long g, string unit)
            {
                if (g == 0)
                {
                    if (started) zero = true;
                    return;
                }
                if (started && (zero || g < 1000)) sb.Append(Digits[0]);
                sb.Append(g == 2 && unit.Length > 0 ? "两" : g < 10_000 ? Four((int)g) : Amount(g)).Append(unit);
                started = true;
                zero = false;
            }
            Group(n / 100_000_000, "亿");
            Group(n / 10_000 % 10_000, "万");
            Group(n % 10_000, "");
            string r = sb.ToString();
            return r.StartsWith("一十", StringComparison.Ordinal) ? r.Substring(1) : r;
        }

        private static readonly string[] Units = { "千", "百", "十", "" };

        private static string Four(int g)
        {
            var sb = new StringBuilder();
            bool any = false, zero = false;
            int[] d = { g / 1000, g / 100 % 10, g / 10 % 10, g % 10 };
            for (int i = 0; i < 4; i++)
            {
                if (d[i] == 0)
                {
                    if (any) zero = true;
                    continue;
                }
                if (zero) sb.Append(Digits[0]);
                sb.Append(i == 0 && d[i] == 2 ? "两" : Digits[d[i]]).Append(Units[i]);
                any = true;
                zero = false;
            }
            return sb.ToString();
        }
    }
}
