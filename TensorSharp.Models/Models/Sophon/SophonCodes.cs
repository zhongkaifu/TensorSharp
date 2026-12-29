// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

using TensorSharp.Runtime;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// The talker's vocabulary: 2048 speech codes, then control ids. What a reply's prompt is made of, and what the first code
    /// of a frame may be.
    /// </summary>
    internal static class SophonCodes
    {
        // The talker's own control ids.
        public const int Pad = 2148, Bos = 2149, Eos = 2150, Think = 2154, ThinkBos = 2156, ThinkEos = 2157;

        // The thinker's ids the talker's text rows are made of.
        public const int TextPad = 151671, TextBos = 151672, TextEos = 151673;

        /// <summary><c>&lt;|im_start|&gt;assistant\n</c>, the prompt's first rows.</summary>
        public static ReadOnlySpan<int> Role => new[] { 151644, 77091, 198 };

        /// <summary>Rows of a reply's prompt: the role, six of control ids and the voice, and the first text token's.</summary>
        public const int PromptRows = 10;

        /// <summary>The languages the talker names, by their ISO 639-1 codes.</summary>
        public static IReadOnlyDictionary<string, int> Languages { get; } = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase)
        {
            ["zh"] = 2055, ["en"] = 2050, ["de"] = 2053, ["es"] = 2054, ["ja"] = 2058, ["fr"] = 2061, ["ko"] = 2064, ["ru"] = 2069, ["it"] = 2070, ["pt"] = 2071,
        };

        private static readonly Dictionary<string, string> s_languageNames = new(StringComparer.OrdinalIgnoreCase)
        {
            ["chinese"] = "zh", ["english"] = "en", ["german"] = "de", ["spanish"] = "es", ["japanese"] = "ja", ["french"] = "fr", ["korean"] = "ko", ["russian"] = "ru",
            ["italian"] = "it", ["portuguese"] = "pt",
        };

        /// <summary>The two-letter code of a language given by its code, a regional one (<c>zh-CN</c>) or its English name, or
        /// null for none.</summary>
        public static string LanguageCode(string language)
        {
            if (string.IsNullOrWhiteSpace(language)) return null;
            string name = language.Trim();
            return s_languageNames.TryGetValue(name, out string code) ? code : name.Split('-', '_')[0].ToLowerInvariant();
        }

        /// <summary>Codes that sound as silence. The first frames of a reply take none: with only a speaker vector to start
        /// from, the decoder otherwise now and then falls silent instead of speaking.</summary>
        private static readonly int[] s_silence = { 212, 215, 462, 619, 690, 763, 951, 1181, 1318, 1657, 1879, 1995 };

        private const int SilenceFreeFrames = 6, LeastFrames = 2;

        /// <summary>Leave in <paramref name="logits"/> what frame <paramref name="frame"/> may start with: a speech code (not 0,
        /// which the project never draws), or the end where <paramref name="mayEnd"/> says the text was read whole.</summary>
        public static void Allow(Span<float> logits, int frame, bool mayEnd)
        {
            float end = logits[Eos];
            logits[0] = float.NegativeInfinity;
            logits[SophonCodecDecoder.CodebookSize..].Fill(float.NegativeInfinity);
            if (frame < SilenceFreeFrames)
                foreach (int code in s_silence) logits[code] = float.NegativeInfinity;
            if (mayEnd && frame >= LeastFrames) logits[Eos] = end;
        }

        /// <summary>How the project draws a frame's first code. A temperature of 0 takes the best.</summary>
        public static SamplingConfig Sampling(float temperature, int seed) => new()
        {
            Temperature = temperature, TopK = 50, TopP = 1f, MinP = 0f, RepetitionPenalty = 1.05f, PenaltyLastN = -1, Seed = seed, StopRepetition = false,
        };

        /// <summary>The project's draw temperature, of the first code and of the predictor's.</summary>
        public const float DefaultTemperature = 0.7f;
    }
}
