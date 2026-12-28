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
using System.Globalization;
using System.Numerics;
using System.Text;
using System.Text.Json;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// JSON as a model writes it: without spaces, and with a backslash only before what cannot stand in a string as it is. (.NET's
    /// encoders write Chinese, an emoji or the <c>&amp;</c> of <c>R&amp;D</c> by their numbers. Held to those, Qwen4 took four to
    /// five times the tokens for a Chinese label, and a client that shows a reply's text shows the numbers.)
    /// </summary>
    internal static class JsonText
    {
        public static string Of(string value) => Write(new StringBuilder(value.Length + 8), value).ToString();

        public static string Of(JsonElement value) => Write(new StringBuilder(), value).ToString();

        /// <summary>The document of a text that a model wrote. Half of a surrogate pair among its escapes, which JSON allows and
        /// no text can hold, reads as U+FFFD: <see cref="JsonElement.GetString"/> would throw at it.</summary>
        public static JsonDocument Parse(string json, JsonDocumentOptions options = default) => JsonDocument.Parse(WithWholePairs(json), options);

        internal static string WithWholePairs(string json)
        {
            if (!json.Contains("\\ud", StringComparison.OrdinalIgnoreCase)) return json;
            var text = new StringBuilder(json.Length);
            for (int i = 0, length; i < json.Length; i += length)
            {
                int unit = EscapedUnit(json, i);
                bool pair = unit is >= 0xD800 and <= 0xDBFF && EscapedUnit(json, i + 6) is >= 0xDC00 and <= 0xDFFF;
                // (Another escape is two characters: the second of two backslashes begins none.)
                length = Math.Min(pair ? 12 : unit >= 0 ? 6 : json[i] == '\\' ? 2 : 1, json.Length - i);
                if (unit is >= 0xD800 and <= 0xDFFF && !pair) text.Append("\\ufffd");
                else text.Append(json, i, length);
            }
            return text.ToString();
        }

        /// <summary>The number of the escape at <paramref name="at"/>, -1 where none stands.</summary>
        private static int EscapedUnit(string json, int at) =>
            at + 6 <= json.Length && json[at] == '\\' && json[at + 1] == 'u'
                && ushort.TryParse(json.AsSpan(at + 2, 4), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out ushort unit) ? unit : -1;

        /// <summary>A number's value as text, the same for every way to write it (1, 1.0 and 10e-1) and by all its digits: a double keeps
        /// 15 to 17 of them, so that 9007199254740992.5 reads as a whole number and 9007199254740993 as the one before it.</summary>
        internal static string ValueOf(JsonElement number)
        {
            (string digits, BigInteger power) = DigitsOf(number);
            return $"{digits}e{power}";
        }

        /// <summary>Whether a number is whole, by all its digits.</summary>
        internal static bool IsWhole(JsonElement number) => DigitsOf(number).Power.Sign >= 0;

        /// <summary>The digits of a number between the zeros at either end, with its sign, and the power of ten of the last one.</summary>
        private static (string Digits, BigInteger Power) DigitsOf(JsonElement number)
        {
            string text = number.GetRawText();
            int exponent = text.AsSpan().IndexOfAny('e', 'E');
            string mantissa = exponent < 0 ? text : text[..exponent];
            int point = mantissa.IndexOf('.');
            string digits = (point < 0 ? mantissa : mantissa.Remove(point, 1)).TrimStart('-', '0'), kept = digits.TrimEnd('0');
            if (kept.Length == 0) return ("0", 0);
            BigInteger power = digits.Length - kept.Length - (point < 0 ? 0 : mantissa.Length - point - 1);
            if (exponent >= 0) power += BigInteger.Parse(text.AsSpan(exponent + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);
            return (text[0] == '-' ? "-" + kept : kept, power);
        }

        internal static StringBuilder Write(StringBuilder text, string value)
        {
            text.Append('"');
            foreach (char c in value)
                _ = c switch
                {
                    '"' or '\\' => text.Append('\\').Append(c),
                    '\b' => text.Append("\\b"),
                    '\f' => text.Append("\\f"),
                    '\n' => text.Append("\\n"),
                    '\r' => text.Append("\\r"),
                    '\t' => text.Append("\\t"),
                    < ' ' => text.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture)),
                    _ => text.Append(c),
                };
            return text.Append('"');
        }

        internal static StringBuilder Write(StringBuilder text, JsonElement value)
        {
            string between = "";
            switch (value.ValueKind)
            {
                case JsonValueKind.String:
                    return Write(text, value.GetString()!);
                case JsonValueKind.Array:
                    text.Append('[');
                    foreach (JsonElement item in value.EnumerateArray())
                    {
                        Write(text.Append(between), item);
                        between = ",";
                    }
                    return text.Append(']');
                case JsonValueKind.Object:
                    text.Append('{');
                    foreach (JsonProperty member in value.EnumerateObject())
                    {
                        Write(Write(text.Append(between), member.Name).Append(':'), member.Value);
                        between = ",";
                    }
                    return text.Append('}');
                default:
                    return text.Append(value.GetRawText());
            }
        }
    }
}
