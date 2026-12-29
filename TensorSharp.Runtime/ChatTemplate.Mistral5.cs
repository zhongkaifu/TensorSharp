// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace TensorSharp.Runtime
{
    public static partial class ChatTemplate
    {
        internal const string Mistral5ThinkOpen = "[THINK]";
        internal const string Mistral5ThinkClose = "[/THINK]";
        internal const string Mistral5ToolCalls = "[TOOL_CALLS]";
        internal const string Mistral5Args = "[ARGS]";
        internal const string Mistral5CallId = "[CALL_ID]";
        internal const string Mistral5EndOfTurn = "</s>";
        internal const string Mistral5Image = "[IMG]";

        /// <summary>
        /// The <c>reasoning_effort</c> Mistral 5's template reads (<see cref="ChatProtocol.TemplateReasoningEffort"/>): it knows low, high
        /// and max, renders high when it is given none and raises on anything else. OpenAI's <c>xhigh</c>, the level above high, is max;
        /// medium, which the model was not trained on, is high. There is no level without reasoning: a request that turns thinking off runs
        /// at low (<see cref="ReasoningEffort.ForRequest"/>).
        /// </summary>
        public static string? Mistral5TemplateReasoningEffort(string? level, bool enableThinking, string? template)
            => level?.Trim().ToLowerInvariant() switch
            {
                null or "" => null,
                ReasoningEffort.Low => ReasoningEffort.Low,
                ReasoningEffort.XHigh or "max" => "max",
                _ => ReasoningEffort.High,
            };

        /// <summary>
        /// Mistral 5's chat format (the GGUF's <c>tokenizer.chat_template</c>, which mirrors mistral_common's tokenizer v15): a
        /// <c>[SYSTEM_PROMPT]</c> block a system message; before the first user turn the tools, <c>[AVAILABLE_TOOLS][{..}, ..][/AVAILABLE_TOOLS]</c>,
        /// and <c>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]</c>; <c>[INST]..[/INST]</c> a user turn; an assistant turn's
        /// reasoning as <c>[THINK]..[/THINK]</c>, its text, its calls as <c>[TOOL_CALLS]name[ARGS]{..}</c> and <c>&lt;/s&gt;</c>; and
        /// <c>[TOOL_RESULTS]..[/TOOL_RESULTS]</c> a result, in the order of the calls they answer. Messages of one role in a row are one turn,
        /// their texts a blank line apart. There is no generation prompt: the model opens its reply itself, with <c>[THINK]</c>. BOS is the
        /// tokenizer's (<c>add_bos_token</c>).
        /// <para>
        /// A message's images (<see cref="ChatMessage.ImagePaths"/>) stand before its text, one <c>[IMG]</c> each, which the multimodal
        /// injector widens into the image's rows; the one image of a turn whose text comes first moves to the front, as in the template.
        /// </para>
        /// <para>
        /// A control token that a text spells out stays text (<see cref="BpeTokenizer.QuotedMark"/>), as in mistral_common, which encodes the
        /// parts of a prompt one by one: a tool's result cannot close itself and open a user's turn.
        /// </para>
        /// <para>
        /// A prompt without a user turn is the host's own probe for the prefix that conversations share
        /// (<c>ChatGenerationPipeline.ComputeSharedPrefixTokens</c>). It ends with the tools and settings, which any first user turn opens with.
        /// </para>
        /// </summary>
        /// <param name="reasoningEffort">low, high or max (<see cref="Mistral5TemplateReasoningEffort"/>); null is high.</param>
        /// <param name="continues">Leave a turn of the assistant's that ends the conversation open, for the model to go on with it (the template's
        /// <c>prefix</c>). A reply to a finished one is nothing that the format has.</param>
        public static string RenderMistral5(List<ChatMessage> messages, List<ToolFunction>? tools = null, string? reasoningEffort = null, bool continues = false)
            => RenderMistral5(messages, tools, reasoningEffort, continues, images: null);

        /// <summary>The images of a conversation in the order of their <c>[IMG]</c>s in its prompt.</summary>
        internal static List<string> Mistral5Images(List<ChatMessage> messages)
        {
            var images = new List<string>();
            RenderMistral5(MapDeveloperRoleToSystem(messages), tools: null, reasoningEffort: null, continues: false, images);
            return images;
        }

        /// <summary>
        /// The conversation with the results of parallel calls in the order of the calls they answer, which is how the format tells them apart (it
        /// has no ids); results that name no call follow. The same list where they are.
        /// </summary>
        internal static List<ChatMessage> ToolResultsInOrderOfCalls(List<ChatMessage> messages)
        {
            List<ChatMessage> ordered = messages;
            var calls = new List<string?>();
            for (int i = 0; i < messages.Count; i++)
            {
                bool first = i == 0 || messages[i - 1].Role != messages[i].Role;
                if (messages[i].Role == "assistant")
                {
                    if (first) calls.Clear();
                    calls.AddRange((messages[i].ToolCalls ?? new()).Select(call => call.Id));
                }
                if (messages[i].Role != "tool" || !first) continue;
                int count = messages.Skip(i).TakeWhile(m => m.Role == "tool").Count();
                List<ChatMessage> results = messages.GetRange(i, count), sorted = results
                    .OrderBy(r => !string.IsNullOrEmpty(r.ToolCallId) && calls.IndexOf(r.ToolCallId) is >= 0 and int at ? at : int.MaxValue).ToList();
                calls.Clear();
                if (sorted.SequenceEqual(results)) continue;
                if (ReferenceEquals(ordered, messages)) ordered = new(messages);
                for (int k = 0; k < count; k++) ordered[i + k] = sorted[k];
            }
            return ordered;
        }

        private static string RenderMistral5(List<ChatMessage> messages, List<ToolFunction>? tools, string? reasoningEffort, bool continues,
            List<string>? images)
        {
            messages = ToolResultsInOrderOfCalls(messages);
            var sb = new StringBuilder();
            bool opened = false, afterText = false, imageMoved = false;
            int strip = -1;
            var calls = new List<ToolCall>();
            for (int i = 0; i < messages.Count; i++)
            {
                ChatMessage message = messages[i];
                bool first = i == 0 || messages[i - 1].Role != message.Role;
                int end = i;   // of the messages of this role in a row
                while (end + 1 < messages.Count && messages[end + 1].Role == message.Role) end++;
                bool last = end == i;
                if (first || message.Role == "system") afterText = false;
                switch (message.Role)
                {
                    case "system":
                        sb.Append("[SYSTEM_PROMPT]").Append(Quoted(message.Content)).Append("[/SYSTEM_PROMPT]");
                        break;
                    case "user":
                        if (!opened) AppendMistral5Opening(sb, tools, reasoningEffort);
                        opened = true;
                        if (first)
                        {
                            List<ChatMessage> turn = messages.GetRange(i, end - i + 1);
                            imageMoved = turn.Sum(ImageCount) == 1 && turn.Exists(m => !string.IsNullOrEmpty(m.Content))
                                && turn.FindLast(m => ImageCount(m) > 0 || !string.IsNullOrEmpty(m.Content))!.Content is null or "";
                            sb.Append("[INST]").Append(imageMoved ? Mistral5Image : "");
                            if (imageMoved) images?.Add(turn.Find(m => ImageCount(m) > 0)!.ImagePaths![0]);
                        }
                        AppendMistral5Content(sb, message, ref afterText, withImages: !imageMoved, images: images);
                        if (last) sb.Append("[/INST]");
                        break;
                    case "assistant":
                        if (first)
                        {
                            calls.Clear();
                            // A turn of text alone loses its trailing spaces.
                            strip = messages.FindIndex(i, end - i + 1, m => !string.IsNullOrEmpty(m.Thinking)) >= 0 ? -1
                                : messages.FindLastIndex(end, end - i + 1, m => !string.IsNullOrEmpty(m.Content));
                        }
                        if (!string.IsNullOrEmpty(message.Thinking))
                        {
                            sb.Append(Mistral5ThinkOpen).Append(Quoted(message.Thinking)).Append(Mistral5ThinkClose);
                            afterText = false;
                        }
                        AppendMistral5Content(sb, message, ref afterText, withImages: false, strip: i == strip);
                        if (message.ToolCalls != null) calls.AddRange(message.ToolCalls);
                        if (last)
                        {
                            foreach (ToolCall call in calls)
                            {
                                sb.Append(Mistral5ToolCalls).Append(Quoted(call.Name)).Append(Mistral5Args);
                                var arguments = new StringBuilder();
                                AppendPythonJson(arguments, JsonSerializer.SerializeToElement(call.Arguments ?? new Dictionary<string, object?>()));
                                sb.Append(Quoted(arguments.ToString()));
                            }
                            if (!continues || end < messages.Count - 1 || calls.Count > 0) sb.Append(Mistral5EndOfTurn);
                        }
                        break;
                    case "tool":
                        sb.Append("[TOOL_RESULTS]");
                        afterText = false;
                        AppendMistral5Content(sb, message, ref afterText, withImages: true, images: images);
                        sb.Append("[/TOOL_RESULTS]");
                        break;
                    default:
                        throw new UnknownMessageRoleException(
                            $"Mistral 5's chat format has no message role '{message.Role}': it has system (or developer), user, assistant and tool.");
                }
            }
            if (!opened) AppendMistral5Opening(sb, tools, reasoningEffort);
            return sb.ToString();
        }

        private static int ImageCount(ChatMessage message) => message.ImagePaths?.Count ?? 0;

        // What the vocabulary's control tokens look like. (Another word in such brackets takes the mark too, which changes nothing.)
        private static readonly Regex Mistral5ControlToken = new(@"\[(?=/?[A-Z_]+\])|<(?=(?:/?s|unk|pad|SPECIAL_[0-9]+)>)", RegexOptions.Compiled);

        /// <summary>A text of the caller's, in which nothing is a control token.</summary>
        private static string Quoted(string? text) => Mistral5ControlToken.Replace(text ?? "", "$0" + BpeTokenizer.QuotedMark);

        /// <summary>A message's images, an <c>[IMG]</c> each, and its text. <paramref name="images"/> takes the images written.</summary>
        private static void AppendMistral5Content(StringBuilder sb, ChatMessage message, ref bool afterText, bool withImages, bool strip = false,
            List<string>? images = null)
        {
            if (withImages && ImageCount(message) is > 0 and int count)
            {
                sb.Insert(sb.Length, Mistral5Image, count);
                images?.AddRange(message.ImagePaths!);
                afterText = false;
            }
            if (string.IsNullOrEmpty(message.Content)) return;
            sb.Append(afterText ? "\n\n" : "").Append(Quoted(strip ? message.Content.TrimEnd(' ') : message.Content));
            afterText = true;
        }

        private static void AppendMistral5Opening(StringBuilder sb, List<ToolFunction>? tools, string? reasoningEffort)
        {
            if (tools is { Count: > 0 })
            {
                var listed = new StringBuilder("[");
                for (int i = 0; i < tools.Count; i++)
                {
                    listed.Append(i > 0 ? ", " : "").Append("{\"type\": \"function\", \"function\": {\"name\": ");
                    AppendPythonJsonString(listed, tools[i].Name ?? "");
                    listed.Append(", \"description\": ");
                    AppendPythonJsonString(listed, tools[i].Description ?? "");
                    listed.Append(", \"parameters\": ");
                    AppendMistral5Parameters(listed, tools[i]);
                    listed.Append("}}");
                }
                sb.Append("[AVAILABLE_TOOLS]").Append(Quoted(listed.Append(']').ToString())).Append("[/AVAILABLE_TOOLS]");
            }
            sb.Append("[MODEL_SETTINGS]{\"reasoning_effort\": \"").Append(string.IsNullOrEmpty(reasoningEffort) ? ReasoningEffort.High : reasoningEffort)
                .Append("\"}[/MODEL_SETTINGS]");
        }

        private static void AppendMistral5Parameters(StringBuilder sb, ToolFunction tool)
        {
            if (tool.ParametersSchemaJson != null)
            {
                using JsonDocument schema = JsonDocument.Parse(tool.ParametersSchemaJson);
                AppendPythonJson(sb, schema.RootElement);
            }
            else if (tool.Parameters.Count == 0 && tool.Required.Count == 0)
                sb.Append("{}");
            else
                AppendPythonJson(sb, JsonSerializer.SerializeToElement(((Dictionary<string, object>)BuildToolDeclaration(tool)["function"])["parameters"]));
        }
    }
}
