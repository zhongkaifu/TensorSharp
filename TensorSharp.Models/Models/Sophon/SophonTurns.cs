// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Text;

using TensorSharp.Models.Audio;
using TensorSharp.Runtime;

namespace TensorSharp.Models.Sophon
{
    /// <summary>How the thinker is asked whether its user has finished speaking: the project's question, word for word (the options
    /// stand in the order it was tuned with), and when the project's server asks it.</summary>
    internal static class SophonTurns
    {
        /// <summary>What a reply that the user cut short ends with in the conversation the thinker sees, in every language.</summary>
        public const string Interrupted = "……（被用户打断）";

        public static readonly SpokenTurnPolicy Policy = new()
        {
            Checks = new SpokenTurnCheck[] { new(0.2, 0.95f), new(0.35, 0.85f), new(0.5, 0.7f), new(0.8, 0.5f), new(1.3, 0.35f), new(2.0, 0.25f) },
            LongestSilenceSeconds = 2.0,
            Backchannel = 0.5f,
            HistoryTurns = 8,
            HistorySpeechSeconds = 120,
        };

        // Each option's place among the states: finished, unfinished, back-channel, hesitating.
        private static readonly int[] s_statesZh = { 1, 3, 2, 0 }, s_statesEn = { 2, 1, 0, 3 };

        private static readonly string[] s_optionsZh = { "话说完了，可以接话", "句子没说完，还在继续", "简短附和，不是要接话", "还在组织语言，或要求先等一下" };

        private static readonly string[] s_optionsEn =
        {
            "finished, the assistant can reply", "not finished, still talking", "just a backchannel, not taking the turn", "hesitating or asking to wait",
        };

        // The end of the last reply is enough to tell what the user is answering.
        private const int MostSaid = 300;

        /// <summary>The question after <paramref name="lastReply"/>, in Chinese unless <paramref name="language"/> is another.</summary>
        public static SpokenTurnQuestion Question(string language, string lastReply, int[][] letters)
        {
            bool chinese = language is null or "zh";
            int[] states = chinese ? s_statesZh : s_statesEn;
            string[] options = chinese ? s_optionsZh : s_optionsEn;
            string said = LastOf(lastReply);
            var text = new StringBuilder();
            if (said.Length > 0)
                text.Append(chinese ? $"助手刚才说的是：“{said}”" : $"The assistant had just said: \"{said}\"").Append("\n\n");
            text.Append(chinese ? "用户说：" : "The user said: ").Append(ChatTemplate.SophonAudioPlaceholder).Append("\n\n")
                .Append(chinese ? "问题：用户现在处于什么话轮状态？\n\n选项：\n" : "Question: Has the user finished speaking?\n\nOptions:\n");
            for (int i = 0; i < states.Length; i++) text.Append((char)('A' + i)).Append(". ").Append(options[states[i]]).Append('\n');
            text.Append('\n').Append(chinese ? "请只回答正确选项的字母。" : "Answer with only the letter of the correct option.");
            return new SpokenTurnQuestion(text.ToString(), letters, states);
        }

        private static string LastOf(string reply)
        {
            string words = string.Join(' ', (reply ?? string.Empty).Split((char[])null, StringSplitOptions.RemoveEmptyEntries));
            if (words.Length <= MostSaid) return words;
            int start = words.Length - MostSaid;
            return words[(char.IsLowSurrogate(words[start]) ? start + 1 : start)..];
        }
    }
}
