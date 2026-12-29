// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;

namespace TensorSharp.Models.Sophon
{
    /// <summary>What the project's own server puts to the thinker, word for word: the prompts it was tuned with. Only
    /// <see cref="AsTheUserSpeaks"/> is not the project's.</summary>
    internal static class SophonPrompts
    {
        private const string SystemZh =
            "你是智子（Sophon），AI降临派（Adventists AI）训练的 Sophon 系列模型，能听、能看，也能说。" +
            "你会直接听到用户的语音，你的回复会被直接合成为语音说出来。请像真人对话一样，用自然的口语一两句话回应用户，" +
            "注意用户的情绪。只写要说出口的话，不要写括号说明、表情或格式符号；数字、日期、金额、" +
            "符号和英文缩写都直接写成口语念法。需要时可以用声音标签表现笑声、咳嗽和重读。";

        private const string SystemEn =
            "You are Sophon, a model of the Sophon series trained by Adventists AI (AI降临派); you can hear, see and " +
            "speak. You hear the user's speech directly, and your reply will be spoken aloud. Respond the way a person " +
            "would in conversation, in one or two natural spoken sentences, paying attention to the user's emotion. " +
            "Write only the words to be spoken: no parenthetical notes, emoji or formatting; write numbers and symbols " +
            "the way they are read aloud. When it fits, you may use sound tags for laughter, coughs and emphasis.";

        private const string AsTheUserSpeaks = "用户说哪种语言，就用哪种语言回答。If the user speaks English, answer in English.";

        /// <summary>The system prompt of a conversation in <paramref name="language"/>. Null, a language nobody named, gets the
        /// Chinese one and the rule to answer as the user speaks. Asked aloud in Chinese and in English, sampled, with and without
        /// a client's functions beside the prompt, the model answered 217 of 217 questions in their language. Under the English
        /// prompt it answered 5 of 45 Chinese ones in English once the functions, described in English, were there, and under the
        /// Chinese one without the rule 21 of 48 English ones in Chinese.</summary>
        public static string System(string language) => language switch { null => SystemZh + AsTheUserSpeaks, "zh" => SystemZh, _ => SystemEn };

        private const string ToolsZh =
            "你可以调用上面列出的工具。需要用工具时：先用一句很短的口语告诉用户你要做什么（比如“我帮你查一下”），" +
            "然后立刻按格式输出工具调用；工具名、参数和格式都不会被念出来，也不要在口语里复述它们。拿到工具结果后，" +
            "用一两句自然的口语把结果告诉用户。闲聊或你自己就能回答的问题，不要调用工具。";

        private const string ToolsEn =
            "You can call the tools listed above. When you need one: first say one very short spoken phrase about what " +
            "you're doing (e.g. \"Let me check that\"), then immediately output the tool call in the required format; " +
            "the tool name, arguments and format are never spoken, so don't repeat them out loud. When the tool result " +
            "comes back, tell the user the result in one or two natural spoken sentences. For chit-chat or anything " +
            "you can answer yourself, don't call a tool.";

        /// <summary>What the system prompt of a spoken conversation adds where it has tools. The 4B model does not follow it: under any
        /// prompt that says its words will be spoken it called no function for 24 questions, spoken or typed, that needed one of
        /// three. Without a prompt it called the right one for 11 of the spoken questions and for 16 of the typed ones.</summary>
        public static string Tools(string language) => language is null or "zh" ? ToolsZh : ToolsEn;
    }
}
