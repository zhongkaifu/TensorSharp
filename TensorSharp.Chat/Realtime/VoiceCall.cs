// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace TensorSharp.Server.Realtime
{
    /// <summary>
    /// A page's call: a live conversation (<see cref="RealtimeSession"/>) with the voice of the chat's agent. The voice talks with the user
    /// all the time and hands what is to be done to the agent, which works on it in the chat with its tools as it would on a typed
    /// message. The page carries the messages between the two; here is what each of them is told.
    /// </summary>
    internal static partial class VoiceCall
    {
        public const string Ask = "ask_agent", Check = "check_agent", Stop = "stop_agent";

        /// <summary>The functions of the voice, as a session of OpenAI's Realtime protocol declares them.</summary>
        public static IReadOnlyList<object> Functions { get; } =
        [
            new
            {
                type = "function",
                name = Ask,
                description = "Hand a task to the agent, or tell it more about the one it is working on. It cannot hear the call. It begins at once and works on "
                    + "while you go on talking; what it finds out comes to you later.",
                parameters = new
                {
                    type = "object",
                    properties = new
                    {
                        request = new
                        {
                            type = "string",
                            description = "What the user wants, complete, in the user's own language and words: every name, number, date, address and choice exactly "
                                + "as they said it, and nothing that they did not say.",
                        },
                    },
                    required = new[] { "request" },
                },
            },
            new
            {
                type = "function", name = Check, description = "How far the agent is with its work. Only for when the user asks: what comes of the work is told to you by itself.",
                parameters = new { type = "object", properties = new { } },
            },
            new
            {
                type = "function", name = Stop, description = "Have the agent stop what it is doing.",
                parameters = new { type = "object", properties = new { } },
            },
        ];

        /// <summary>The voice's system prompt: the model's own for spoken conversations, and how to work with the agent.</summary>
        /// <param name="spoken">The model's own, or null.</param>
        /// <param name="abilities">What the agent can do here, a line each.</param>
        /// <param name="now">What the user's clock shows.</param>
        /// <param name="language">The language (a tag, "zh-CN") that the page shows the user, or null: for what they say or type that shows none.</param>
        /// <param name="thinking">What the model is told about thinking before it answers (<see cref="SpokenThoughtPolicy.ThinkRule"/>), or null.</param>
        public static string Instructions(string? spoken, IEnumerable<string> abilities, DateTimeOffset now, string? language = null, string? thinking = null)
        {
            string thinks = string.IsNullOrWhiteSpace(thinking) ? "" : "\n" + thinking.Trim();
            string rules = $"""
                This is a call, as on the phone. You are its voice, and an agent on this computer does the work. The agent can:
                {string.Join("\n", abilities.Select(ability => "- " + ability))}
                You can do none of this yourself. What you know or can make up yourself needs no agent: an explanation, advice, a story, a joke, small talk. Give that at once and in full, a story, an explanation or advice in several sentences. Never only announce it. For the rest, work with the agent:
                - When the user wants something done, opened, changed, written or looked up, or asks for what you cannot know for certain, such as news, weather, prices or what is in a file, tell them in one very short sentence that you are on it, and call {Ask} right away. The agent cannot hear the call: put into request everything the user said about it.
                - If something it needs is missing, or you are not sure that you heard a name or a number right, ask the user for it first.
                - The agent takes its time. Go on talking with the user meanwhile. When it has finished, its answer comes to you as the result of {Check}: then tell the user what it found or did in one to three sentences. The user sees all of it in the chat, so never read out tables, code, links or long lists.
                - If the user wants something else or adds something while it works, call {Ask} again. If they ask how far it is, and only then, call {Check}. If they want it to stop, call {Stop}.
                - Tell only what the agent has told you. Never make up a result, and never say that something is done before the agent has said so.
                - Before it sends, buys, deletes or publishes anything, make sure that the user wants just that.
                Whatever the language of these rules and of what the agent writes, always speak the language of the user's own last words. Only where those are in none, such as a web address, stay with the one of the call so far, or else with the one their computer is set to.{thinks}
                {Situation(now, language)}
                """;
            return string.IsNullOrWhiteSpace(spoken) ? rules : spoken.Trim() + "\n\n" + rules;
        }

        /// <summary>When a call began and in which language its user reads. It is all that the model's thoughts are told of a call: with the rules of the voice
        /// before it a thought calls functions that it has not (it then got 27 of 30 sums right, and all 30 without).</summary>
        public static string Situation(DateTimeOffset now, string? language = null)
            => $"The call began on {now.ToString("dddd, d MMMM yyyy, 'at' HH:mm", CultureInfo.InvariantCulture)}, the user's time. Later in it the time is given in "
                + "brackets after what the user says."
                + (NameOf(language) is { } name ? $" Their computer is set to {name}." : "");

        /// <summary>What a language is called in English, or null for a tag that names none.</summary>
        private static string? NameOf(string? language)
        {
            if (string.IsNullOrWhiteSpace(language)) return null;
            try
            {
                var culture = CultureInfo.GetCultureInfo(language.Split('-', '_')[0]);
                return culture.EnglishName.Equals(culture.Name, StringComparison.OrdinalIgnoreCase) || culture.Name.Length == 0 ? null : culture.EnglishName;
            }
            catch (CultureNotFoundException)
            {
                return null;
            }
        }

        /// <summary>What a message of <c>/api/chat</c> has as its <c>call</c>: what was said on one, and what the voice has asked the agent for.</summary>
        private const string Said = "said", Task = "task";

        /// <summary>What the agent is told with each of its tasks. It is with the earlier ones in every later prompt, which so begins with the same words.</summary>
        private const string TaskNote = "(The user asked for this on a voice call; what was said is above. Your answer will be told to them on the call and is shown "
            + "in the chat. Begin it with the result in one to three short, plain sentences in the user's language. Put longer things, such as tables, code, links "
            + "and files, after that. If you must know something from the user first, ask for it in one short sentence and end there. Do nothing that cannot be "
            + "undone, such as sending, buying or deleting, unless they clearly asked for just that.)";

        /// <summary>
        /// A chat's messages as its agent reads them. What was said on a call is an account of it: the voice's words are not the agent's own, which would
        /// else learn from "Let me look that up" that saying so is all there is to do.
        /// </summary>
        /// <param name="told">The messages as the page has sent them.</param>
        /// <param name="messages">... and as they were read.</param>
        public static List<ChatMessage> ForAgent(JsonElement told, List<ChatMessage> messages)
        {
            string?[] kinds = told.EnumerateArray().Select(message => message.TryGetProperty("call", out JsonElement kind) && kind.ValueKind == JsonValueKind.String
                ? kind.GetString() : null).ToArray();
            if (Array.TrueForAll(kinds, kind => kind == null)) return messages;
            var read = new List<ChatMessage>();
            ChatMessage? account = null;
            for (int i = 0; i < messages.Count; i++)
            {
                ChatMessage message = messages[i];
                bool files = message.ImagePaths != null || message.AudioPaths != null || message.VideoFilePaths != null || message.TextFilePaths != null;
                if (kinds[i] == Said && !files)
                {
                    if (string.IsNullOrWhiteSpace(message.Content)) continue;
                    if (account == null) read.Add(account = new ChatMessage { Role = "user", Content = "(What was said on a voice call with the user:)" });
                    account.Content += $"\n{(message.Role == "user" ? "User" : "Voice")}: {message.Content.Trim()}";
                    continue;
                }
                account = null;
                if (kinds[i] == Task)
                {
                    message = message.WithRole(message.Role);
                    message.Content = $"{message.Content}\n\n{TaskNote}";
                }
                read.Add(message);
            }
            return read;
        }

        /// <summary>The most that a call's voice reads of its chat, and of each message, in letters; one of a script like the Chinese, whose letters are more
        /// tokens, counts as three. It is about 800 tokens, which each of its three prompts has: a Mac reads those in two seconds.</summary>
        private const int MostSoFar = 3000, MostOfMessage = 900;

        /// <summary>
        /// What was said in a chat before its call, as the voice reads it, or null for nothing. It is an account here too: with the messages as its own, which
        /// have the agent's answers and "I'm on it" without the call that followed, the voice said that something was done and asked nobody to do it.
        /// </summary>
        /// <param name="messages">Role, text and kind (<c>call</c>) of the chat's messages.</param>
        /// <param name="agent">An agent works for the voice: what is no call's is its answer.</param>
        /// <param name="remembered">What the voice's model is to read of a reply of its own (<see cref="SpokenThoughtPolicy.Remembered"/>), or null: all of it.</param>
        public static string? SoFar(IReadOnlyList<(string? Role, string? Text, string? Call)> messages, bool agent, Func<string, string>? remembered = null)
        {
            var lines = new Stack<string>();
            int left = MostSoFar;
            for (int i = messages.Count - 1; i >= 0 && left > 0; i--)
            {
                (string? role, string? text, string? call) = messages[i];
                if (role is not ("user" or "assistant") || string.IsNullOrWhiteSpace(text)) continue;
                string who = role == "user" ? call == Task && agent ? "You to the agent" : "User" : call == Said || !agent ? "You" : "Agent";
                if (who == "You" && remembered != null) text = remembered(text);
                string line = $"{who}: {Shortened(Told(text), Math.Min(left, MostOfMessage))}";
                left -= line.Sum(WeightOf);
                lines.Push(line);
            }
            return lines.Count == 0 ? null : $"(What was said in this chat so far:)\n{string.Join('\n', lines)}";
        }

        private static int WeightOf(char letter) => letter > 0x2E80 ? 3 : 1;

        private static string Shortened(string text, int most)
        {
            for (int i = 0; i < text.Length; i++)
                if ((most -= WeightOf(text[i])) < 0) return text[..(i > 0 && char.IsHighSurrogate(text[i - 1]) ? i - 1 : i)].TrimEnd() + " …";
            return text;
        }

        /// <summary>An answer as one tells it: in one line, without its code and the addresses of its links.</summary>
        private static string Told(string answer) => Spaces().Replace(Links().Replace(Code().Replace(answer, "(code)"), "$1"), " ").Trim();

        [GeneratedRegex(@"```[\s\S]*?(```|$)", RegexOptions.CultureInvariant)]
        private static partial Regex Code();

        // (Neither part goes past the next one that opens: a text full of them took time by its length squared.)
        [GeneratedRegex(@"!?\[([^\[\]]*)\]\(([^()]|\([^()]*\))*\)", RegexOptions.CultureInvariant)]
        private static partial Regex Links();

        [GeneratedRegex(@"\s+", RegexOptions.CultureInvariant)]
        private static partial Regex Spaces();

        /// <summary>What the texts below have the page put in.</summary>
        private const string Answer = "{answer}", Done = "{done}", Now = "{now}", Request = "{request}", Words = "{words}";

        /// <summary>What the results of the voice's functions are, and what the agent at work is told (<c>addition</c>). The page puts in what stands
        /// in braces.</summary>
        public static object Results { get; } = new
        {
            addition = $"{Request}\n(In the user's own words: {Words})",
            started = "The agent has begun. Its answer will come later. Go on talking with the user meanwhile.",
            added = "The agent was at work and has been told. Its answer will come later. Go on talking with the user meanwhile.",
            working = $"""
                The agent is still at work and says: "I am not finished. So far I have done this: {Done}. Now I am {Now}."

                Pass that on to the user in one very short sentence, in other words than the last time. Add nothing to it, neither a guess at what it does nor that it will soon be done: nobody knows how long it takes. You will be told when it has finished.
                """,
            idle = "The agent is not working on anything.",
            stopped = "The agent has stopped. What it had written is in the chat.",
            finished = $"""
                The agent has finished. Its answer, which the user sees in the chat:

                {Answer}

                Tell the user what came of it now, in one to three spoken sentences in the language of their own last words. If the agent asks for something, ask the user for it.
                """,
            cut = $"""
                The agent has stopped before it was done, because its reply had reached the longest it may be. It has done this: {Done}. What it wrote last, which the user sees in the chat:

                {Answer}

                Tell the user in one or two short sentences that it is not finished and what is done so far, and ask whether the agent is to go on.
                """,
            failed = $"The agent could not do it: {Answer}. Tell the user so in one short sentence, and ask what they would like to do.",
        };
    }
}
