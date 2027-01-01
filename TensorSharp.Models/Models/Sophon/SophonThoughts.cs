// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;

using TensorSharp.Models.Audio;
using TensorSharp.Runtime;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// How Sophon-Realtime v2 thinks while it speaks: what the project's own server puts to the thinker, word for word, and when it does. The
    /// thinker has no system prompt but the facts about itself: the conversation's is for the replies' words.
    /// </summary>
    internal static partial class SophonThoughts
    {
        /// <summary>"So the answer is" in other languages. (The project's server says it in English in all of them. A prompt that asks for the user's language instead
        /// has it said in words that nothing tells from others: of 130 spoken puzzles 119 were right then, and 127 with the project's.)</summary>
        private static readonly Dictionary<string, string> s_conclusions = new()
        {
            ["zh"] = "所以答案是", ["de"] = "Die Antwort ist also", ["es"] = "Así que la respuesta es", ["fr"] = "Donc la réponse est", ["it"] = "Quindi la risposta è",
            ["pt"] = "Então a resposta é", ["ja"] = "答えは", ["ko"] = "그래서 답은", ["ru"] = "Итак, ответ:",
        };

        public static readonly SpokenThoughtPolicy Policy = new()
        {
            Facts = Facts,
            // (Asked about 211 spoken questions in Chinese and English on an A40: at least 0.71 for the 94 that had something to work out, but for how many hours a week
            // has, and at most 0.64 for the 117 that had not, but for how many minutes an hour has. Without "from what is given", "between two moments" and what is
            // told, six of these were at 0.60 and more, among them what day it is, and two of those at 0.46 and less.)
            Judgement = new("What the user wants is either (A) worked out from what is given: a sum, the time or days between two moments, a count, a comparison, a puzzle, "
                + "a question of logic; or (B) told, explained, recommended, done or talked about, from what I know: a fact, the time now, the weather, a story. It is (",
                Yes: "A", No: "B", Least: 0.67),
            OnlyAnnounces = OnlyAnnounces,
            // (Not the project's, whose thought only hears the turn: of 130 spoken puzzles 121 were right without the words and 127 with them, after
            // two thirds of the thinking; of 60 short sums 57 and 60.)
            Heard = words => $"(What the user said, written down: {words})",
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
            SystemPrompt = SophonPrompts.SystemV2,
            Concludes = "So the answer is",
            ConcludesIn = language => s_conclusions.GetValueOrDefault(language),
            // (It reads in its earlier replies what they said, not that they thought: of 20 sums and dates in three calls it thought about 6, and had 14 right.)
            Answers = ["So the answer is", .. s_conclusions.Values],
            SaysItThinks = text => Announcement().Match(text) is { Length: > 0 } said && said.Length < text.Length && Thinking().IsMatch(said.Value) ? said.Length + 1 : 0,
            Remembered = text => s_still.Replace(text, "") is { Length: > 0 } said ? said : text,
            Conclusion = Conclusion,
            Sayable = Sayable,
            Fillers = language => language == "zh" ? s_fillersZh : language == "en" ? s_fillersEn : null,
            Promises = text => !Invitation().IsMatch(text),
            StillThinking = language => language == "zh" ? s_stillZh : s_stillEn,
            CallNotice = language => s_moments.GetValueOrDefault(language, s_moments["en"]),
            ThinkFunction = new ToolFunction
            {
                Name = "think",
                // On a call it thought about 26 of 30 sums, 58 of 60 puzzles and 2 of 97 everyday questions with these words and the rule below, and about
                // 22, 14 and 5 with "call this first, before you say anything": it explained most puzzles at once.
                Description = "Take a moment to think before you answer the user yourself. Call this for every answer that has to be calculated, counted, compared or "
                    + "reasoned out: every sum, age, date and price, every puzzle, question of logic and choice between options, however easy it looks. First say in a few "
                    + "words, in the language the user speaks, that you will work it out, and then call this at once. Say nothing of the answer before that.",
            },
            ThinkRule = "When an answer of your own has to be calculated, counted or reasoned out, however easy it looks, never work it out aloud: say in a few words that "
                + "you are working it out, and call think right away.",
            // (The longest of 44 sentences ahead of a call took 6 s. Two of 16 spoken puzzles were explained without a thought, and wrongly.)
            UnthoughtSeconds = 10,
            // (Of 74 questions that a function answers the longest took 4.2 s, and the shortest of 16 puzzles 8.3 s, of which 3 were answered at once, 2 wrongly.)
            LongTurnSeconds = 6,
            Announces = text => Announcement().Match(text).Length,
            WorksOut = WorksOut,
            StatesNumber = StatesNumber,
            LeastForNumber = 0.85,
            LeadSeconds = 1.2,
            QuietSeconds = 0.8,
            // The project's server concludes after 3 s, and its engine for slower machines after 30 s. In 80 replies to 40 spoken puzzles on an A40, the 56
            // that concluded from the whole thought were right and 22 of the 24 that did after 3 s; on an M5 Pro the latter were 13 of 16, 11 of them right.
            HoldTokens = 400,
            HoldSeconds = 30,
            // (On the telephone a silence of 8 s is taken for a lost connection.)
            SilenceSeconds = 5,
            EndSeconds = 8,
            EndsPassage = text => SentenceEnd().IsMatch(text) && IsClause(text),
            SecondsOf = text => text.Sum(c => IsWide(c) ? 0.22 : 0.065),
        };

        /// <summary>The longest announcement that ended a reply took 12 s. What asks something back leaves the turn to the user, and what only says that it is working something out is
        /// thought about.</summary>
        private const double LongestAnnouncement = 15;

        private static SpokenJudgement OnlyAnnounces(string text)
        {
            string words = text.Trim();
            if (words.Length == 0 || words[^1] is '?' or '？' || Policy.SecondsOf(words) > LongestAnnouncement || Policy.SaysItThinks(words) == words.Length) return null;
            return new($"My whole reply was: \"{words}\" Was that (A) just an announcement, with the story, the explanation, the advice or the work itself still to come; or (B) the reply "
                + "itself? It was (", Yes: "A", No: "B", Least: 0.7);
        }

        private static readonly string[] s_fillersEn = { " Let me", " Hold on, let me" }, s_fillersZh = { " 让我", " 等一下，我" };

        private static readonly string[] s_stillEn = { " I'm still thinking.", " Bear with me.", " I need a little longer." },
            s_stillZh = { "我还在想。", "请再等一下。", "还需要一点时间。" };

        private static readonly Regex s_still = new($@"\s*({string.Join('|', s_stillEn.Concat(s_stillZh).Select(words => Regex.Escape(words.Trim())))})", RegexOptions.CultureInvariant);

        /// <summary>It fits a question as well as something to do. (The project's server says "Let me check." and "我查一下。" before either.)</summary>
        private static readonly Dictionary<string, string> s_moments = new()
        {
            ["en"] = "One moment.", ["zh"] = "好的，稍等。", ["de"] = "Einen Moment, bitte.", ["es"] = "Un momento, por favor.", ["fr"] = "Un instant, s'il vous plaît.",
            ["it"] = "Un momento, per favore.", ["pt"] = "Um momento, por favor.", ["ja"] = "少々お待ちください。", ["ko"] = "잠시만 기다려 주세요.", ["ru"] = "Одну минуту.",
        };

        [GeneratedRegex(@"^\W*(let me know\b|让我知道)", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        private static partial Regex Invitation();

        /// <summary>What a reply is about to do, up to the first mark: after one, a guess may follow. ("我来算一下，12减5加8等于15。") No alternative may
        /// be made of two others: it is tried on every piece of a reply, and thirty times "当然可以" would take minutes.</summary>
        [GeneratedRegex(@"^\W*((sure|okay|ok|of course|certainly|absolutely|all ?right|right|got it|on it|no problem)\W+)*(i['’]ll|i will|i['’]m going to|i am going to|let me)\b([^,.:;!?\n]|[,.:](?=\d))*|"
            + @"^\W*((好的?|行|没问题|当然|可以|嗯|收到|明白了?)\W*)*(我(马上|现在|这就|先|来|会|去|帮|给)|让我)([^，。：；！？,:;!?\n]|[,:](?=\d))*", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        private static partial Regex Announcement();

        /// <summary>("我来处理一下" and "我来查一下数据" are about something else.)</summary>
        [GeneratedRegex(@"\b(work\b.*\b(out|through)|figure|calculate|compute|count|reason|think)\b|算|想|数[一数清下]|(?<![处整管办助料])理|分析|推[理算导断]", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        private static partial Regex Thinking();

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

        [GeneratedRegex("answer is|答案是|Antwort ist|respuesta es|réponse est|risposta è|resposta é|答えは|답은|ответ:", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        private static partial Regex Answer();

        [GeneratedRegex(@"^\W*(yes|no|valid|invalid|true|false|是的|不是|对|不对)\b\W|\b(is|are|was|were)\s+(not\s+)?(deductively\s+|logically\s+)?(valid|invalid)\b|"
            + @"\b(does|do)\s*(n.t|not)\s+(logically\s+)?follow\b|\bnot\s+valid\b|不成立|是成立", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        private static partial Regex Verdict();

        [GeneratedRegex(@"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b|"
            + @"[一二三四五六七八九十两]个|\b(mon|tues|wednes|thurs|fri|satur|sun)day\b|(星期|礼拜|周)[一二三四五六日天]", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        private static partial Regex Number();

        /// <summary>Where the text first gives the answer, a verdict, a number or a day of the week.</summary>
        public static int Conclusion(string text)
        {
            int first = -1;
            foreach (Regex states in new[] { Answer(), Verdict(), Number() })
                if (states.Match(text) is { Success: true } match && (first < 0 || match.Index < first)) first = match.Index;
            return first;
        }

        [GeneratedRegex(@"\d[\d,.]*|[零〇一二两三四五六七八九十百千万亿]+|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(thir|four|fif|six|seven|eigh|nine)teen|"
            + @"(twen|thir|for|fif|six|seven|eigh|nine)ty|hundred|thousand|million)\b", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        private static partial Regex Term();

        /// <summary>What stands between the terms of a sum. ("10-15" and "24/7" are none.)</summary>
        private static readonly string[] s_operators =
        {
            "+", "−", "×", "*", "÷", " - ", " / ", " x ", " plus ", " minus ", " times ", " multiplied by ", " divided by ", "加", "加上", "减", "减去", "乘", "乘以", "除以",
        };

        private static readonly SearchValues<char> s_opening = SearchValues.Create(" \t\n\"“「*");

        /// <summary>Whether two numbers stand in a text with an operator between them. Null: its end may still become that. (Not a number alone that comes after
        /// words, as in "put the three" or "December 31st, 2026": it seldom is a sum's, and a voice that has begun would stand still for each.)</summary>
        public static bool? WorksOut(string text)
        {
            for (Match term = Term().Match(text); term.Success; term = term.NextMatch())
            {
                string rest = text[(term.Index + term.Length)..];
                bool? mayBecome = text.AsSpan(0, term.Index).ContainsAnyExcept(s_opening) ? false : null;
                foreach (string between in s_operators)
                {
                    // (" + " is one as well.)
                    string after = between[0] == ' ' ? rest : rest.TrimStart();
                    if (between.StartsWith(after, StringComparison.OrdinalIgnoreCase)) return string.IsNullOrWhiteSpace(after) ? mayBecome : null;
                    if (!after.StartsWith(between, StringComparison.OrdinalIgnoreCase)) continue;
                    after = after[between.Length..].TrimStart();
                    if (after.Length == 0) return null;
                    if (Term().Match(after) is { Success: true, Index: 0 }) return true;
                }
            }
            return false;
        }

        /// <summary>("One" and "一个" are articles more often than numbers.)</summary>
        [GeneratedRegex(@"\d|\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(thir|four|fif|six|seven|eigh|nine)teen|(twen|thir|for|fif|six|seven|eigh|nine)ty|half|dozen|hundred|"
            + @"thousand|million)\b|[二三四五六七八九十百千两]+[多几]?[个只天岁年月日号点小时分钟秒元块人次样件本张条位周倍半]|\b(mon|tues|wednes|thurs|fri|satur|sun)day\b|(星期|礼拜|周)[一二三四五六日天]",
            RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        private static partial Regex Figure();

        [GeneratedRegex(@"([二三四五六七八九十百千两][多几]?|星期|礼拜|周)$")]
        private static partial Regex MayBeFigure();

        public static bool? StatesNumber(string text) => Figure().IsMatch(text) ? true : MayBeFigure().IsMatch(text) ? null : false;

        /// <summary>The words at the end of a text with which <see cref="Answer"/>, <see cref="Verdict"/> or <see cref="Number"/> may begin.</summary>
        [GeneratedRegex(@"(\b(answer|is|are|was|were|do|does|not|a|on|deductively|logically)\W+|答案?|不成?|是成?|星期?|礼拜?|周|[一二三四五六七八九十两])+$",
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
