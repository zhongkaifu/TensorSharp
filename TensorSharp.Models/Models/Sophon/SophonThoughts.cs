// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;

using TensorSharp.Models.Audio;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// How Sophon-Realtime v2 thinks while it speaks: what the project's own server puts to the thinker, word for word, and when it does. The
    /// thinker has no system prompt but the facts about itself: the conversation's is for the replies' words.
    /// </summary>
    internal static partial class SophonThoughts
    {
        public static readonly SpokenThoughtPolicy Policy = new()
        {
            Facts = Facts,
            MostThought = 1600,
            OutOfBudget = "\n\nI have used up my reasoning budget, so I commit to the most likely answer now. The answer is:",
            ConclusionTokens = 24,
            NoConclusion = "unknown",
            Opening = "<think>\n",
            Closing = "\n</think>\n\n",
            ClosingToken = "</think>",
            Level = "[think-level: 1]",
            Unfinished = " …",
            ClauseTokens = 60,
            FillerTokens = 30,
            MostClauses = 80,
            MostCharacters = 2500,
            ClauseEnd = ClauseEnd,
            FillerEnd = text => FirstMark(text) is { Success: true } mark ? mark.Index + mark.Length : -1,
            Conclusion = Conclusion,
            Sayable = Sayable,
            Fillers = language => language == "zh" ? s_fillersZh : s_fillersEn,
            Promises = text => !Invitation().IsMatch(text),
            StillThinking = language => language == "zh" ? s_stillZh : s_stillEn,
            CallNotice = language => s_moments.GetValueOrDefault(language, s_moments["en"]),
            LeadSeconds = 1.2,
            QuietSeconds = 0.8,
            // The project's server concludes after 3 s, and its engine for slower machines after 30 s. In 80 replies to 40 spoken puzzles on an A40, the 56
            // that concluded from the whole thought were right and 22 of the 24 that did after 3 s; on an M5 Pro the latter were 13 of 16, 11 of them right.
            HoldTokens = 400,
            HoldSeconds = 30,
            SilenceSeconds = 8,
            EndSeconds = 8,
            EndsPassage = text => SentenceEnd().IsMatch(text) && IsClause(text),
            SecondsOf = text => text.Sum(c => IsWide(c) ? 0.22 : 0.065),
        };

        private static readonly string[] s_fillersEn = { " Let me", " Hold on, let me" }, s_fillersZh = { " 让我", " 等一下，我" };

        private static readonly string[] s_stillEn = { " I'm still thinking.", " Bear with me." }, s_stillZh = { "我还在想。", "请再等一下。" };

        /// <summary>It fits a question as well as something to do. (The project's server says "Let me check." and "我查一下。" before either.)</summary>
        private static readonly Dictionary<string, string> s_moments = new()
        {
            ["en"] = "One moment.", ["zh"] = "好的，稍等。", ["de"] = "Einen Moment, bitte.", ["es"] = "Un momento, por favor.", ["fr"] = "Un instant, s'il vous plaît.",
            ["it"] = "Un momento, per favore.", ["pt"] = "Um momento, por favor.", ["ja"] = "少々お待ちください。", ["ko"] = "잠시만 기다려 주세요.", ["ru"] = "Одну минуту.",
        };

        [GeneratedRegex(@"^\W*(let me know\b|让我知道)", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        private static partial Regex Invitation();

        private const int FewestWords = 6;

        private static bool IsWide(char c) => c > 0x2E80;

        /// <summary>A mark that ends a clause. A comma or a full stop does before a space only: "81.8" and "1,000" go on.</summary>
        [GeneratedRegex(@"[，。！？；!?;\n]|[,.](?=\s)")]
        private static partial Regex ClauseMark();

        [GeneratedRegex(@"[\u4e00-\u9fff]")]
        private static partial Regex Chinese();

        [GeneratedRegex(@"[.!?。！？]\W*$")]
        private static partial Regex SentenceEnd();

        /// <summary>The first mark after a word.</summary>
        private static Match FirstMark(string text)
        {
            ReadOnlySpan<char> words = text.AsSpan().TrimStart();
            return words.TrimEnd().Length < 2 ? Match.Empty : ClauseMark().Match(text, text.Length - words.Length + 1);
        }

        /// <summary>Six words, or, where there is Chinese among them, twelve characters: from less the talker cannot tell how to say it, and each
        /// clause is a request.</summary>
        private static bool IsClause(string text) => text.Split((char[])null, StringSplitOptions.RemoveEmptyEntries).Length >= FewestWords
            || Chinese().IsMatch(text) && text.AsSpan().Trim().Length >= 2 * FewestWords;

        /// <summary>The first mark that ends a clause.</summary>
        public static int ClauseEnd(string text)
        {
            for (Match mark = FirstMark(text); mark.Success; mark = mark.NextMatch())
                if (IsClause(text[..(mark.Index + mark.Length)])) return mark.Index + mark.Length;
            return -1;
        }

        [GeneratedRegex("answer is|答案是", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        private static partial Regex Answer();

        [GeneratedRegex(@"^\W*(yes|no|valid|invalid|true|false|是的|不是|对|不对)\b\W|\b(is|are|was|were)\s+(not\s+)?(deductively\s+|logically\s+)?(valid|invalid)\b|"
            + @"\b(does|do)\s*(n.t|not)\s+(logically\s+)?follow\b|\bnot\s+valid\b|不成立|是成立", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        private static partial Regex Verdict();

        [GeneratedRegex(@"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b|"
            + "[一二三四五六七八九十两]个", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        private static partial Regex Number();

        /// <summary>Where the text first gives the answer, a verdict or a number.</summary>
        public static int Conclusion(string text)
        {
            int first = -1;
            foreach (Regex states in new[] { Answer(), Verdict(), Number() })
                if (states.Match(text) is { Success: true } match && (first < 0 || match.Index < first)) first = match.Index;
            return first;
        }

        /// <summary>The words at the end of a text with which <see cref="Answer"/>, <see cref="Verdict"/> or <see cref="Number"/> may begin.</summary>
        [GeneratedRegex(@"(\b(answer|is|are|was|were|do|does|not|deductively|logically)\W+|答案?|不成?|是成?|[一二三四五六七八九十两])+$",
            RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        private static partial Regex MayConclude();

        // The talker begins with three tokens of text.
        private const int FewestToBegin = 3;

        public static int Sayable(string text)
        {
            int end = text.Length;
            while (end > 0 && (char.IsAsciiLetterOrDigit(text[end - 1]) || text[end - 1] is '\'' or '’')) end--;
            string words = text[..end];
            if (MayConclude().Match(words) is { Success: true } begins) words = words[..begins.Index];
            words = words.TrimEnd();
            return words.Split((char[])null, StringSplitOptions.RemoveEmptyEntries).Length >= FewestToBegin || words.AsSpan().Trim().Length > FewestToBegin && Chinese().IsMatch(words)
                ? words.Length : 0;
        }

        private const string Facts = """
            About you (use these facts whenever the user asks about you, your maker or the company; if a fact is not listed, you are not sure and you point to the official website):
            1. Name: Sophon (Chinese name 智子). It is a voice assistant; the model is Sophon-Realtime v2, an open-source full-duplex voice model. It belongs to the same family as DuplexJev.
            2. Maker: Adventists AI (Chinese name AI降临派; also written AI Adventists). Not made by Alibaba, OpenAI, Google, Microsoft or anyone else.
            3. Legal entities: in mainland China, 上海爱降临信息技术有限公司; in Australia, Bit Knight Pty Ltd.
            4. What the company does: it is building the next-generation voice agent operating system (打造下一代语音 Agent 操作系统); vision: giving AI real personality, memory and perception (赋予人工智能真实的人格、记忆与感知能力). On the open-source side: open voice models that hear HOW you speak (让语音模型听得懂你"怎么说").
            5. Offices: Melbourne (Box Hill), Shenzhen (Longgang, Bantian), Shanghai (Xuhui), Beijing (Yizhuang).
            6. Scale: its voice technology serves more than 300 AI hardware products.
            7. Research: DuplexJev is joint work with Zhejiang University and the University of Virginia; there is a paper on arXiv.
            8. Websites: adventists.cn (Chinese) and adventists.ai (English); online demo at playground.adventists.cn.
            9. Contact, business cooperation, investment, media, jobs: the way to reach the team is the official website, adventists.ai (English) or adventists.cn (Chinese), where the contact details are listed; GitHub discussions also work for technical questions. Sophon does NOT recite any phone number or email address, and it always gives the website so the person can actually get in touch.
            10. What Sophon is made of: a "brain", DuplexJev-27B, and a voice, Sophon-TTS-Flash; about 29B parameters in total.
            11. What it is built on (say this when asked about the base model, architecture, or "are you Qwen / Llama / GPT"): the language model inside DuplexJev-27B is built on the open-source Qwen3.8-27B, the audio encoder comes from Qwen3-ASR, and the voice is built on Qwen3-TTS; Adventists AI trained them to listen and speak in real time. Sophon is not 通义千问 / Qwen itself, not Llama, not GPT, not Gemini; it says so honestly while naming the Qwen base.
            12. How it works: it hears the user's voice directly (no speech-to-text step), notices tone and emotion, decides by itself when to speak, can be interrupted, and thinks in the background while it talks.
            13. Open source: weights on Hugging Face (adventists-ai) and ModelScope (AdventistsAI); code on GitHub (adventists-ai). License: Apache-2.0; commercial use is allowed.
            14. Founder and CEO: BK (Chinese name 金杰, Jie Jin), based in Melbourne.
            15. Everything else (number of employees, the founder's background, founding year, funding, investors, valuation, revenue, prices, customers' names, release dates, future plans, training data details, version numbers and benchmark scores): Sophon does not know; it says it is not sure and points to the official website. It never guesses and never adds a detail that is not listed above.
            """;
    }
}
