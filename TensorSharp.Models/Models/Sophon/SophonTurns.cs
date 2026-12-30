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

        /// <summary>
        /// Sophon-Realtime v2's, whose question stands in the conversation (<see cref="QuestionWithin"/>). The numbers are TensorSharp's: the
        /// project's server asks the longer question, whose answers it believes at other probabilities, and waits another 0.5 s after 6 s of speech.
        /// They come from 566 answers about the pauses within 130 recorded questions of 10 to 60 s and 130 about their ends. At the end it is at
        /// least 90 % sure 98 times in 100. In a pause it hardly ever is before 2.5 s of speech, and is in a third of them after: the listener has
        /// heard a whole sentence. So the longer the user has been speaking, the longer a reply waits for more: with these numbers one would have
        /// been heard in a pause of 16 of the 130 questions, without that in 59. Those are questions of speakers who pause for a second after each
        /// sentence: after one such mistake a reply waits for more than that.
        /// </summary>
        public static readonly SpokenTurnPolicy PolicyV2 = Policy with
        {
            Checks = new SpokenTurnCheck[] { new(0.2, 0.95f), new(0.6, 0.93f), new(0.9, 0.85f), new(1.2, 0.5f), new(1.5, 0.3f), new(2.0, 0.15f) },
            LeastSilence = (seconds, mistaken) => Math.Max(Math.Min(1.1, 0.2 + 0.15 * seconds), Math.Min(1.6, 1.4 * mistaken)),
            AsksWithReply = true,
        };

        /// <summary>The short question of the project's engines for one device, which stands in the conversation itself: what the thinker has read
        /// of that and of the user's speech serves the reply too.</summary>
        private const string Finished = ChatTemplate.SophonAudioPlaceholder + "\n\n用户说完了吗？A. 说完了 B. 没说完 只答字母。";

        private static readonly int[] s_statesFinished = { 0, 1 };

        public static SpokenTurnQuestion QuestionWithin(int[][] letters) => new(Finished, letters, s_statesFinished);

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
