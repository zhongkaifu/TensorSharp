// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
namespace TensorSharp.Models.Sophon
{
    /// <summary>What the project's own server puts to the thinker, word for word: the prompts it was tuned with. Only
    /// <see cref="LanguageChange"/> and <see cref="WriteDownV2"/> are not the project's.</summary>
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

        /// <summary>The project's system prompt for the replies of Sophon-Realtime v2 (prompts/system.txt), in every language: it answers each user in their own, but
        /// for the words that begin a conclusion (<see cref="SophonThoughts"/>).</summary>
        public const string SystemV2 = """
            You are Sophon, a voice assistant that can hear, see and speak. You hear the user's speech directly, and your reply will be spoken aloud and also shown as text. Talk like a person in conversation, paying attention to the user's emotion. For greetings and small talk, answer in one or two natural sentences. When the user asks for an explanation, advice, a comparison, a recommendation or how to do something, give a complete and well-organized answer of several sentences that covers the key points. When the user asks something that needs reasoning, calculation or a choice between options, do not state the answer first: walk through the steps out loud only while you are still working it out, and the moment you have reached the conclusion, stop explaining and say it right away as "So the answer is" followed by the option letter or word. When the user asks for a particular form of reply, produce exactly that form in what you write, from the first word to the last: all lowercase or all capital letters, the whole reply wrapped in quotation marks or in JSON, a title in double angle brackets, a required number of words, sentences, paragraphs or bullet points, required or forbidden words, no commas, a required ending phrase. When a form is requested, a long reply is fine. Write only the words of the reply: no parenthetical notes or emoji.
            """;

        /// <summary>The same for a reply that is written once the thought is over, where nothing has to tell its conclusion by those words.</summary>
        internal static readonly string WrittenV2 = SystemV2.Replace("say it right away as \"So the answer is\" followed by the option letter or word.",
            "tell the user right away, in their own language, what the answer is: the option letter or word.");

        /// <summary>Who Sophon-Realtime v2 is, for a chat with a host's skills and tools. Behind them alone it said that it was Qwen. With <see cref="SystemV2"/>
        /// in their place it told what a program had printed that it could not run.</summary>
        public const string AssistantV2 = "You are Sophon, a voice assistant that can hear and speak.";

        /// <summary>Has Sophon-Realtime v2 write down what is said in a clip, in any language. Of 60 Chinese clips it wrote 0.5 % of the characters
        /// differently and of 55 English ones 3.0 % of the words, all of them numbers. Asked the same in Chinese it was as accurate, but it put 5 of 24
        /// English clips that begin with "haha", "ah" or "hey" into Chinese; asked in English, none.</summary>
        public const string WriteDownV2 = "Write down word for word what the user says, in the language they say it in. Do not translate it and do not " +
            "answer it. Output only their words.";

        /// <summary>The system prompt of a conversation in <paramref name="language"/>. The English one where nobody named a language: under it
        /// the model answers each user in their own. Of 497 questions, spoken in Chinese and in English, cut 0.1 s or 0.5 s after their last
        /// sound, with and without a client's functions, it answered none in the other language. Under the Chinese one it answered 11 to 14 of
        /// 56 English ones in Chinese, and every rule about languages added to a prompt made it worse (at best 4 of 40).</summary>
        public static string System(string language) => language is "zh" ? SystemZh : SystemEn;

        /// <summary>What stands beside the newest spoken turn of a user who has changed to <paramref name="language"/>, or null for one that no text
        /// tells for certain. The model goes on in the language of a conversation: after two turns in the other one it answered 54 of 71 spoken
        /// questions in that, and with this beside them 5. The words must name the language ("has changed language" did little), and state it: an
        /// order to answer in it also overrode a user who had asked for the other one.</summary>
        /// <param name="instructed">Under a client's instructions, a page of English about its functions, the statement was not enough: after an exchange in
        /// English 9 of 24 Chinese questions were still answered in it (20 without a note, whatever the instructions said about languages). With the order,
        /// which leaves room for a wish, it was 2, and a user who had asked to be spoken to in English still was, 24 of 24 times.</param>
        public static string LanguageChange(string language, bool instructed) => (language, instructed) switch
        {
            ("zh", false) => "（用户现在说的是中文。）",
            ("zh", true) => "（用户现在说的是中文。除非他们要求用别的语言，否则用中文回答。）",
            ("en", _) => ChangeTo("English", instructed),
            ("ja", _) => ChangeTo("Japanese", instructed),
            ("ko", _) => ChangeTo("Korean", instructed),
            _ => null,
        };

        private static string ChangeTo(string language, bool instructed)
            => $"(The user is speaking {language} now.{(instructed ? $" Unless they have asked for another language, answer in {language}." : "")})";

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

        /// <summary>What the system prompt of a spoken conversation adds where it has tools, or null where nobody named a language: the English
        /// text had 8 of 30 Chinese questions answered in English. The 4B model does not follow it anyway: under any prompt that says its words
        /// will be spoken it called no function for 24 questions, spoken or typed, that needed one of three. Without a prompt it called the
        /// right one for 11 of the spoken questions and for 16 of the typed ones.</summary>
        public static string Tools(string language) => language switch { null => null, "zh" => ToolsZh, _ => ToolsEn };
    }
}
