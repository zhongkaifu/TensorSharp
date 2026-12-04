// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// The OpenAI <c>reasoning_effort</c> levels, as a chat template reads them.
    ///
    /// <para>
    /// Harmony (GPT-OSS) renders a <c>Reasoning: low|medium|high</c> system line;
    /// GLM-5.3 Flash renders its trained <c>Reasoning Effort: Low|High|Max</c> line,
    /// mapping medium or an absent value to Max. GPT-OSS cannot be asked not to
    /// reason - it always opens the <c>analysis</c> channel before its answer - so a
    /// request that explicitly turns thinking off and names no effort is rendered at
    /// <see cref="Low"/> instead (see <see cref="ForRequest"/>). Families without such
    /// a line ignore the value. GLM-5.3 Flash also retains its thinking boundary;
    /// its effort line controls the requested reasoning level.
    /// </para>
    /// </summary>
    public static class ReasoningEffort
    {
        public const string Low = "low";
        public const string Medium = "medium";
        public const string High = "high";

        /// <summary>OpenAI's level above <see cref="High"/>. Qwen 3.8 and Qwen4 templates render it as a level of its
        /// own; a family that renders no such line reads it as <see cref="High"/> (<see cref="Collapse"/>).</summary>
        public const string XHigh = "xhigh";

        /// <summary>The level a request that names none renders at.</summary>
        public const string Default = Medium;

        public static readonly string[] Levels = { Low, Medium, High, XHigh };

        /// <summary>
        /// Canonical spelling of a level in <paramref name="level"/>, or false when
        /// <paramref name="value"/> is not one. Null and empty input are "not given"
        /// (true, level null), never an error.
        /// </summary>
        public static bool TryNormalize(string? value, out string? level)
        {
            level = null;
            if (string.IsNullOrWhiteSpace(value))
                return true;
            foreach (string known in Levels)
            {
                if (string.Equals(known, value.Trim(), StringComparison.OrdinalIgnoreCase))
                {
                    level = known;
                    return true;
                }
            }
            return false;
        }

        /// <summary>The level to render, defaulting an absent or unknown one (low, medium or high:
        /// <see cref="XHigh"/> reads as <see cref="High"/>).</summary>
        public static string Resolve(string? level)
            => TryNormalize(level, out string? known) && known != null ? Collapse(known)! : Default;

        /// <summary>The level as a template that knows only low / medium / high reads it: <see cref="XHigh"/> is
        /// <see cref="High"/>, every other value as it is (null stays null).</summary>
        public static string? Collapse(string? level)
            => string.Equals(level, XHigh, StringComparison.OrdinalIgnoreCase) ? High : level;

        /// <summary>
        /// The level a request runs at: the one it named, else <see cref="Low"/> when it
        /// EXPLICITLY turned thinking off (<c>"think": false</c> in the body, not merely
        /// absent), else null for the family's default. A 256-token GPT-OSS request with
        /// thinking off used to end with <c>finish_reason=length</c> and no content
        /// because the prompt still said <c>Reasoning: medium</c>.
        /// </summary>
        public static string? ForRequest(string? requested, bool thinkExplicitlyFalse)
        {
            TryNormalize(requested, out string? level);
            return level ?? (thinkExplicitlyFalse ? Low : null);
        }
    }
}
