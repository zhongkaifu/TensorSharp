// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System.Globalization;
using System.Text;
using System.Text.Json;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// JSON as a model writes it: without spaces, and with a backslash only before what cannot stand in a string as it is. (.NET's
    /// encoders write Chinese, an emoji or the <c>&amp;</c> of <c>R&amp;D</c> by their numbers. A model that may choose between
    /// labels only by the digits of their characters chooses badly, and a client that shows a reply's text shows the digits.)
    /// </summary>
    internal static class JsonText
    {
        public static string Of(string value) => Write(new StringBuilder(value.Length + 8), value).ToString();

        public static string Of(JsonElement value) => Write(new StringBuilder(), value).ToString();

        private static StringBuilder Write(StringBuilder text, string value)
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

        private static StringBuilder Write(StringBuilder text, JsonElement value)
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
