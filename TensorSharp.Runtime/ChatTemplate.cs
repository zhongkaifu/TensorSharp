// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace TensorSharp.Runtime
{
    public class ChatMessage
    {
        public string Role { get; set; } = string.Empty;
        public string? Content { get; set; } = string.Empty;
        /// <summary>
        /// Optional list of image file paths for multimodal messages.
        /// </summary>
        public List<string>? ImagePaths { get; set; }
        /// <summary>Optional source times for sampled video images, aligned with ImagePaths; ordinary images use null.</summary>
        public List<double?>? ImageTimestamps { get; set; }
        /// <summary>
        /// Optional list of audio file paths for multimodal messages.
        /// </summary>
        public List<string>? AudioPaths { get; set; }
        /// <summary>
        /// Optional list of plain-text file paths. Their contents are normally inlined
        /// into <see cref="Content"/> (for example .txt and .md); when
        /// <see cref="HasFileBackedTextAttachments"/> is true, the service first stages
        /// the complete file for tools or restores that inline representation. The paths
        /// themselves are not directly consumed by the model and also let the per-turn
        /// audit log identify the uploads belonging to this message.
        /// </summary>
        public List<string>? TextFilePaths { get; set; }
        /// <summary>
        /// The names the user knows the <see cref="TextFilePaths"/> files by, in the same
        /// order. Uploads are stored under generated names; this keeps the original
        /// "report.md" so code execution can stage the file under the name the model has
        /// seen in the conversation. Absent from older clients, in which case the stored
        /// file name stands in.
        /// </summary>
        public List<string>? TextFileNames { get; set; }
        /// <summary>
        /// True when the client deliberately kept an attached text file out of
        /// <see cref="Content"/> because the complete upload is meant to be staged for
        /// file/code tools. The Web UI service clears this on its inference clone after
        /// staging, or restores the complete inline text when no readable workspace is
        /// available, so the model is never asked to reason about unseen file contents.
        /// </summary>
        public bool HasFileBackedTextAttachments { get; set; }
        /// <summary>
        /// Every file the user attached to this message, by the stored upload name — the
        /// images and the audio as well as the documents, and only the files the user
        /// actually attached (never a frame extracted from one).
        ///
        /// <para>
        /// <see cref="TextFilePaths"/> answers a narrower question: which uploads had
        /// their text folded into <see cref="Content"/>. That made it the wrong list to
        /// stage into a program's working directory, and the gap was not academic — asked
        /// to turn a photo into a PDF, a model was handed a picture it could see and no
        /// file it could open, and spent the turn inventing paths. This list is what a
        /// tool stages, so "the file you were shown is in your working directory" is true
        /// of every attachment rather than only of the text ones.
        /// </para>
        /// </summary>
        public List<string>? AttachmentPaths { get; set; }
        /// <summary>
        /// The names the user knows <see cref="AttachmentPaths"/> by, in the same order.
        /// Uploads are stored under generated names, and a model told to open
        /// "3f2c…d1.png" has been told nothing.
        /// </summary>
        public List<string>? AttachmentNames { get; set; }
        /// <summary>
        /// True when the message contains sampled video frames. ImageTimestamps
        /// distinguishes timed frames from still images in mixed messages.
        /// </summary>
        public bool IsVideo { get; set; }
        /// <summary>
        /// The video files this message attaches, in attachment order (the Web UI's
        /// <c>videoFilePaths</c>, the saved clip of an OpenAI <c>video_url</c> or Responses
        /// <c>input_video</c> part, the CLI's <c>--video</c>). <see cref="ImagePaths"/> still
        /// carries the frames the host sampled from them, which is what most families see;
        /// a family that samples video itself reads these files instead - LFM3-Omni takes
        /// its own 2 fps frames and the clip's soundtrack from them
        /// (<see cref="Lfm3MediaLayout"/>) and then ignores the pre-sampled frames.
        /// </summary>
        public List<string>? VideoFilePaths { get; set; }
        /// <summary>
        /// Tool calls made by assistant in this message (for multi-turn tool calling).
        /// </summary>
        public List<ToolCall>? ToolCalls { get; set; }
        /// <summary>
        /// For a <c>role: "tool"</c> message, the id of the assistant tool call this
        /// result answers.
        ///
        /// <para>
        /// DeepSeek V4.1 uses this id to put parallel results back into call order
        /// before rendering them positionally. It is also required by the
        /// OpenAI wire format: a <c>tool</c> message there is rejected
        /// outright without <c>tool_call_id</c>, so anything that speaks to a real
        /// OpenAI-compatible endpoint (see <c>SkillsChatClient</c> under
        /// <c>SkillDelivery.Local</c>) has to carry the id through the conversation
        /// rather than re-derive it.
        /// </para>
        /// </summary>
        public string? ToolCallId { get; set; }
        /// <summary>
        /// Thinking/reasoning content produced by the model in this message.
        /// </summary>
        public string? Thinking { get; set; }
        /// <summary>
        /// Raw output tokens produced directly by the model when this assistant message
        /// was generated (in generation order, INCLUDING any thinking/reasoning tokens
        /// and EXCLUDING the EOS token that terminated generation).
        ///
        /// When present, the KV cache prompt renderer splices these tokens directly into
        /// the rendered token sequence instead of re-tokenizing the assistant content.
        /// This guarantees that re-rendering the conversation produces a token sequence
        /// whose prefix exactly matches what the model previously generated, enabling
        /// reliable KV cache reuse across turns.
        /// </summary>
        public List<int>? RawOutputTokens { get; set; }
        /// <summary>
        /// Exact trailing whitespace of the generation prompt that immediately
        /// preceded <see cref="RawOutputTokens"/> when this assistant round was
        /// produced. <c>null</c> means the round predates boundary tracking;
        /// <see cref="string.Empty"/> is a known boundary with no whitespace.
        ///
        /// Templates do not necessarily frame every generation the same way. Gemma 4,
        /// for example, ends an ordinary model prompt with a newline but continues
        /// directly after a tool response. Keeping this tiny piece of lossless metadata
        /// lets the KV prompt renderer reproduce either boundary without guessing from
        /// the final character of a later, structurally different render.
        /// </summary>
        public string? RawPromptTrailingWhitespace { get; set; }

        /// <summary>
        /// The architecture-specific text the generation prompt ended with when
        /// <see cref="RawOutputTokens"/> were produced — Qwen 3.5's <c>&lt;think&gt;\n</c>
        /// or <c>&lt;think&gt;\n\n&lt;/think&gt;\n\n</c>, Gemma 4's empty thought block — or
        /// null for history that was not tracked by this host. The chat template does
        /// not re-emit that framing for a past turn, so the KV renderer puts it back in
        /// front of the raw tokens; it has to be THIS turn's framing, not the current
        /// request's, or a chat whose thinking toggle changed between turns diverges
        /// from the cache at every earlier answer.
        /// </summary>
        public string? RawGenerationSuffix { get; set; }

        /// <summary>
        /// A spoken assistant turn's speech (LFM3-Omni): the codes of every frame whose row the reply decoded, in order, the
        /// end-of-speech frame included. Its <see cref="RawOutputTokens"/> hold one <c>&lt;|audio_out|&gt;</c> per frame; the
        /// multimodal expander gives each its frame's row, so the re-rendered turn is what generation decoded. Null for
        /// every other message.
        /// </summary>
        public IReadOnlyList<int[]>? SpeechFrames { get; set; }
        /// <summary>
        /// Render-only placeholder used by the Gemma 4 GGUF template adapter to put a
        /// cached raw tool-calling round at the template's tool-call position while
        /// retaining structured <see cref="ToolCalls"/> for tool-result rendering.
        /// It never belongs to persisted or wire-format history.
        /// </summary>
        internal string? RawToolCallReplayPlaceholder { get; set; }
        /// <summary>
        /// Explicit cache-control marker scoped to the whole message: a prefix
        /// cache breakpoint at the END of <see cref="Content"/>. A marker on an
        /// individual content part belongs in
        /// <see cref="ContentCacheBreakpoints"/> instead, which can express a
        /// position in the middle of the message.
        /// </summary>
        public CacheControlMarker? CacheControl { get; set; }

        /// <summary>
        /// Character offsets into <see cref="Content"/> at which a content part
        /// carried its own <c>cache_control</c> marker, in ascending order.
        /// <para>
        /// A message assembled from parts concatenates them into one
        /// <see cref="Content"/> string, so a marker on part <i>k</i> means "the
        /// cacheable prefix ends where part <i>k</i> ends", not "at the end of
        /// the message". Collapsing those onto <see cref="CacheControl"/> would
        /// push the breakpoint to the end of the concatenated content and cache
        /// more than the client marked, so the offsets are kept separately.
        /// </para>
        /// </summary>
        public List<int>? ContentCacheBreakpoints { get; set; }

        /// <summary>
        /// Record a content-part breakpoint at <paramref name="offset"/> characters
        /// into <see cref="Content"/>. Callers append in ascending order as they
        /// concatenate the parts; a repeat of the previous offset (two markers with
        /// no text between them) collapses into one.
        /// </summary>
        public void AddContentCacheBreakpoint(int offset)
        {
            ContentCacheBreakpoints ??= new List<int>();
            if (ContentCacheBreakpoints.Count > 0 &&
                ContentCacheBreakpoints[ContentCacheBreakpoints.Count - 1] == offset)
            {
                return;
            }
            ContentCacheBreakpoints.Add(offset);
        }

        /// <summary>
        /// A shallow copy of this message, of the same runtime type, with
        /// <see cref="Role"/> replaced. Lists are shared with the original, so the copy
        /// is for rendering, not for editing.
        /// </summary>
        public ChatMessage WithRole(string role)
        {
            var copy = (ChatMessage)MemberwiseClone();
            copy.Role = role;
            return copy;
        }
    }

    public static partial class ChatTemplate
    {
        private static volatile string[] s_operatorTemplates = Array.Empty<string>();

        /// <summary>
        /// Record a template the operator supplied (<see cref="ChatTemplateFile"/>), which is
        /// then rendered even for a family that bypasses its GGUF template for a purpose-built
        /// renderer (<see cref="ChatProtocol.PreferOwnRenderer"/>). Without this the option
        /// would be ignored on exactly those families, and in silence.
        /// </summary>
        public static void RegisterOperatorTemplate(string template)
        {
            if (string.IsNullOrEmpty(template)) return;
            lock (s_operatorTemplateGate)
            {
                foreach (string known in s_operatorTemplates)
                    if (string.Equals(known, template, StringComparison.Ordinal)) return;
                var next = new string[s_operatorTemplates.Length + 1];
                s_operatorTemplates.CopyTo(next, 0);
                next[^1] = template;
                s_operatorTemplates = next;
            }
        }

        private static readonly object s_operatorTemplateGate = new();

        /// <summary>True when <paramref name="template"/> is one the operator supplied.</summary>
        public static bool IsOperatorTemplate(string? template)
        {
            if (string.IsNullOrEmpty(template)) return false;
            foreach (string known in s_operatorTemplates)
            {
                // The model's config holds the very instance that was registered, so the
                // reference test answers every render; the comparison covers a copy.
                if (ReferenceEquals(known, template)
                    || (known.Length == template.Length && string.Equals(known, template, StringComparison.Ordinal)))
                    return true;
            }
            return false;
        }

        /// <summary>
        /// True when the template mentions OpenAI's <c>developer</c> role as a string
        /// literal (<c>'developer'</c> or <c>"developer"</c>), which is how every template
        /// that handles the role compares against it.
        /// </summary>
        internal static bool TemplateNamesDeveloperRole(string? template) =>
            !string.IsNullOrEmpty(template)
            && (template.Contains("'developer'", StringComparison.Ordinal)
                || template.Contains("\"developer\"", StringComparison.Ordinal));

        /// <summary>
        /// Render <c>developer</c> messages as <c>system</c> ones.
        ///
        /// <para>
        /// OpenAI renamed the instruction role to <c>developer</c> for its reasoning
        /// models, and clients send it to any model they treat as one: pi does so for
        /// every model configured with <c>"reasoning": true</c>. A template that knows
        /// only <c>system</c> skipped the message. The Qwen 3.5 template renders a leading
        /// <c>system</c> message and raises "Unexpected message role" for anything else,
        /// and this engine's <c>raise_exception</c> renders nothing. pi's whole system
        /// prompt (with the skills block merged into it) was missing from the prompt
        /// without any error: 2,041 prompt tokens instead of 6,843 for the same "hello".
        /// llama.cpp maps the role the same way for every template except Harmony's.
        /// </para>
        /// </summary>
        /// <returns><paramref name="messages"/> itself when it holds no developer message.</returns>
        public static List<ChatMessage> MapDeveloperRoleToSystem(List<ChatMessage> messages)
        {
            if (messages == null || !messages.Exists(m => m?.Role == "developer"))
                return messages!;
            var mapped = new List<ChatMessage>(messages.Count);
            foreach (ChatMessage message in messages)
                mapped.Add(message?.Role == "developer" ? message.WithRole("system") : message!);
            return mapped;
        }

        /// <summary>Render the generic ChatML conversation and optional tool declarations.</summary>
        public static string RenderChatMl(List<ChatMessage> messages, bool addGenerationPrompt = true,
            List<ToolFunction>? tools = null, bool enableThinking = false)
        {
            var sb = new StringBuilder();

            if (tools != null && tools.Count > 0)
            {
                sb.Append("<|im_start|>system\nYou are a helpful assistant with access to the following functions. Use them if required -\n");
                sb.Append(JsonSerializer.Serialize(tools, new JsonSerializerOptions { WriteIndented = false }));
                sb.Append("<|im_end|>\n");
            }

            foreach (var msg in messages)
            {
                sb.Append($"<|im_start|>{msg.Role}\n");
                if (msg.ToolCalls != null && msg.ToolCalls.Count > 0)
                {
                    foreach (var tc in msg.ToolCalls)
                    {
                        string tcJson = SerializeToolCall(tc);
                        sb.Append($"\n<tool_call>\n{tcJson}\n</tool_call>");
                    }
                }
                sb.Append($"{msg.Content}<|im_end|>\n");
            }
            if (addGenerationPrompt)
            {
                sb.Append("<|im_start|>assistant\n");
                if (enableThinking)
                    sb.Append("<think>\n");
            }
            return sb.ToString();
        }

        private static string SerializeToolCall(ToolCall tc)
        {
            var obj = new Dictionary<string, object?> { ["name"] = tc.Name, ["arguments"] = tc.Arguments };
            return JsonSerializer.Serialize(obj);
        }

        private static readonly JsonSerializerOptions RelaxedJson = new()
        {
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        };

        /// <summary>A call as the model wrote it: <c>wc -l &lt; notes.txt</c>, not
        /// <c>wc -l \u003C notes.txt</c>, which the model would then copy.</summary>
        private static string SerializeToolCallVerbatim(ToolCall tc)
        {
            var obj = new Dictionary<string, object?> { ["name"] = tc.Name, ["arguments"] = tc.Arguments };
            return JsonSerializer.Serialize(obj, RelaxedJson);
        }

        /// <summary>
        /// The ChatML prompt of Nemotron 3 (Nano, Nano Omni, 3.5 Lightning), as the template in the file writes it:
        ///   - A system turn always comes first, an empty one when the request has none; the tools stand in it.
        ///   - An image is "&lt;image&gt;\n" (several are "&lt;image 1&gt;&lt;image&gt; &lt;image 2&gt;&lt;image&gt;\n"), an audio clip "&lt;so_embedding&gt;\n".
        ///   - An assistant turn before the last question keeps its answer and loses its reasoning, a later one keeps both.
        ///   - Generation prompt: "&lt;|im_start|&gt;assistant\n&lt;think&gt;\n" when thinking is on,
        ///     otherwise "&lt;|im_start|&gt;assistant\n&lt;think&gt;&lt;/think&gt;".
        /// <paramref name="template"/> is the file's own: it decides where the published ones differ
        /// (<see cref="NemotronTemplateRules"/>). Without it the prompt is 3.5 Lightning's.
        /// </summary>
        public static string RenderNemotron(List<ChatMessage> messages, bool addGenerationPrompt = true,
            List<ToolFunction>? tools = null, bool enableThinking = false, string? template = null)
        {
            var sb = new StringBuilder();
            NemotronTemplateRules rules = NemotronTemplateRules.Of(template);
            messages ??= new List<ChatMessage>();
            string? system = messages.Count > 0 && messages[0].Role == "system" ? messages[0].Content ?? "" : null;
            int startIdx = system != null ? 1 : 0;
            bool hasTools = tools != null && tools.Count > 0;

            if (system != null || hasTools || rules.AlwaysSystemTurn)
            {
                sb.Append("<|im_start|>system\n");
                sb.Append(rules.CleansTexts ? DropNemotronThinkingSwitches(system ?? "") : system);
                if (hasTools)
                {
                    if (!string.IsNullOrEmpty(system)) sb.Append("\n\n");
                    AppendNemotronToolsPreamble(sb, tools!);
                }
                sb.Append("<|im_end|>\n");
            }

            int lastUser = messages.FindLastIndex(message => message.Role == "user");
            for (int mi = startIdx; mi < messages.Count; mi++)
            {
                var msg = messages[mi];
                if (msg.Role == "tool")
                {
                    // Wrap consecutive tool messages in a single user block as the template does.
                    bool prevIsTool = mi > startIdx && messages[mi - 1].Role == "tool";
                    if (!prevIsTool)
                        sb.Append("<|im_start|>user\n");
                    sb.Append("<tool_response>\n").Append(msg.Content).Append("\n</tool_response>\n");

                    bool nextIsTool = mi + 1 < messages.Count && messages[mi + 1].Role == "tool";
                    if (!nextIsTool)
                        sb.Append("<|im_end|>\n");
                }
                else if (msg.Role == "assistant")
                {
                    AppendNemotronAssistantTurn(sb, msg, keepsReasoning: mi >= lastUser, rules);
                }
                else // "user" or "system" appearing later
                {
                    sb.Append("<|im_start|>").Append(msg.Role).Append('\n');
                    AppendNemotronUserContent(sb, msg, rules);
                    sb.Append("<|im_end|>\n");
                }
            }

            if (addGenerationPrompt)
            {
                if (enableThinking)
                    sb.Append("<|im_start|>assistant\n<think>\n");
                else
                    sb.Append("<|im_start|>assistant\n<think></think>");
            }

            return sb.ToString();
        }

        /// <summary>Where the published Nemotron 3 templates differ, read from the text of the file's own.</summary>
        /// <param name="AlwaysSystemTurn">A request without a system message still gets the turn, with an empty text.</param>
        /// <param name="CleansTexts">Omni: "/think" and "/no_think" in a text are switches, not text; they are taken out and the text is trimmed.</param>
        /// <param name="ReasoningEndsOnOwnLine">Omni: the reasoning of a turn ends with "\n&lt;/think&gt;\n", not "&lt;/think&gt;".</param>
        private readonly record struct NemotronTemplateRules(bool AlwaysSystemTurn, bool CleansTexts, bool ReasoningEndsOnOwnLine)
        {
            public static NemotronTemplateRules Of(string? template)
            {
                if (template == null)
                    return new NemotronTemplateRules(AlwaysSystemTurn: true, CleansTexts: false, ReasoningEndsOnOwnLine: false);
                string text = template.Replace('\'', '"'); // Jinja takes either quote
                return new NemotronTemplateRules(
                    AlwaysSystemTurn: text.Contains("set system_message = \"\"", StringComparison.Ordinal),
                    CleansTexts: text.Contains(".replace(\"/no_think\", \"\")", StringComparison.Ordinal),
                    ReasoningEndsOnOwnLine: text.Contains("~ \"\\n</think>\\n\" ~", StringComparison.Ordinal));
            }
        }

        private const string NemotronHSystemMarker = "<SPECIAL_10>System";
        private const string NemotronHTurnMarker = "<SPECIAL_11>";
        private const string NemotronHReasoningOn = "{'reasoning': True}";
        private const string NemotronHReasoningOff = "{'reasoning': False}";

        // The Nemotron family's tool convention, word for word as NVIDIA's own templates
        // render it (NVIDIA-Nemotron-Nano-9B-v2; Llama-Nemotron Super v1.5), doubled
        // braces included: Jinja prints them literally. The Reasoning-128K template has no
        // tool syntax of its own. Nemotron-H 8B (Q4_K_M), two tool tasks x 3 seeds per arm:
        // behind a 16k-character skills prompt it called a tool 7 times in 12 with this
        // block and 2 in 12 with the Hermes one; with only the tools, 10 in 12 against 8.
        private const string NemotronToolsPreamble =
            "\n\nYou can use the following tools to assist the user if required:\n<AVAILABLE_TOOLS>[";
        private const string NemotronToolsInstructions =
            "]</AVAILABLE_TOOLS>\n\nIf you decide to call any tool(s), use the following format:\n" +
            "<TOOLCALL>[{{\"name\": \"tool_name1\", \"arguments\": \"tool_args1\"}}, " +
            "{{\"name\": \"tool_name2\", \"arguments\": \"tool_args2\"}}]</TOOLCALL>\n\n" +
            "The user will execute tool-calls and return responses from tool(s) in this format:\n" +
            "<TOOL_RESPONSE>[{{\"tool_response1\"}}, {{\"tool_response2\"}}]</TOOL_RESPONSE>\n\n" +
            "Based on the tool responses, you can call additional tools if needed, correct tool calls " +
            "if any errors are found, or just respond to the user.";

        /// <summary>
        /// True when a <c>nemotron_h</c> GGUF carries the Nemotron-H Reasoning-128K turn
        /// format (<c>&lt;SPECIAL_10&gt;System</c> / <c>&lt;SPECIAL_11&gt;User</c> /
        /// <c>&lt;SPECIAL_11&gt;Assistant</c>) rather than the ChatML format of Nemotron 3
        /// Nano / Omni. Both ship under the same architecture name, so the embedded
        /// template is the only thing that tells them apart; rendering the Reasoning-128K
        /// checkpoints as ChatML fed them <c>&lt;|im_start|&gt;</c> as plain text, and they
        /// answered with <c>&lt;/think&gt;</c> and invented <c>&lt;|im_start|&gt;user</c>
        /// turns in the content.
        /// </summary>
        public static bool IsNemotronHReasoningTemplate(string? template)
            => !string.IsNullOrEmpty(template)
               && template.Contains(NemotronHSystemMarker, StringComparison.Ordinal)
               && template.Contains(NemotronHTurnMarker + "Assistant", StringComparison.Ordinal);

        /// <summary>
        /// Render the Nemotron-H Reasoning-128K chat format (nvidia/Nemotron-H-8B/47B-
        /// Reasoning-128K). Mirrors the shipped template:
        /// <code>
        /// &lt;SPECIAL_10&gt;System\n{system}
        /// \n&lt;SPECIAL_11&gt;User\n{user}\n&lt;SPECIAL_11&gt;Assistant\n[&lt;think&gt;\n | &lt;think&gt;&lt;/think&gt;]{assistant}...
        /// </code>
        /// <para>Reasoning is switched by the <c>{'reasoning': True|False}</c> marker in
        /// the system prompt, which the template also uses to open (<c>&lt;think&gt;\n</c>)
        /// or close (<c>&lt;think&gt;&lt;/think&gt;</c>) the reasoning block after the final
        /// assistant header. The marker is added here from the request's thinking flag
        /// unless the caller's system prompt already carries one. EOS is
        /// <c>&lt;SPECIAL_11&gt;</c>, the same token that opens the next turn.</para>
        /// <para>The added marker goes at the END of the system section, after the system
        /// text and the tool declarations. The shipped template only asks whether the
        /// marker occurs anywhere in <c>messages[0].content</c>, so its position is free,
        /// and at the end the two thinking modes render the same thousands of tokens of
        /// system prompt and tools before they differ. Prepended, they diverged at the
        /// fifth token, and a warm-up or cached prefix of one mode was useless to the
        /// other.</para>
        /// <para>The shipped template has no tool syntax. Tools are declared in the system
        /// prompt with the Nemotron family's own convention (<c>&lt;AVAILABLE_TOOLS&gt;</c>,
        /// calls in <c>&lt;TOOLCALL&gt;[...]&lt;/TOOLCALL&gt;</c>), and a turn's tool results
        /// are fed back as one user turn wrapped in <c>&lt;TOOL_RESPONSE&gt;[...]</c>, so an
        /// agentic loop still sees its results.</para>
        /// </summary>
        public static string RenderNemotronHReasoning(List<ChatMessage> messages, bool addGenerationPrompt = true,
            List<ToolFunction>? tools = null, bool enableThinking = false)
        {
            messages ??= new List<ChatMessage>();
            var sb = new StringBuilder();

            bool hasSystem = messages.Count > 0 && messages[0].Role == "system";
            string system = hasSystem ? (messages[0].Content ?? string.Empty).Trim() : string.Empty;
            string? marker = null;
            bool thinkingOn;
            if (system.Contains(NemotronHReasoningOn, StringComparison.Ordinal))
            {
                thinkingOn = true;
            }
            else if (system.Contains(NemotronHReasoningOff, StringComparison.Ordinal))
            {
                thinkingOn = false;
            }
            else
            {
                thinkingOn = enableThinking;
                marker = enableThinking ? NemotronHReasoningOn : NemotronHReasoningOff;
            }

            if (tools != null && tools.Count > 0)
            {
                var declarations = new List<string>(tools.Count);
                foreach (var tool in tools)
                    declarations.Add(Jinja2Template.ToJson(BuildToolDeclaration(tool)["function"]));
                system += NemotronToolsPreamble + string.Join(", ", declarations) + NemotronToolsInstructions;
            }

            // Last, so both thinking modes share everything before it (see the summary).
            // Without system text the tools block opens the section, minus its separator.
            if (marker != null)
                system = system.Length > 0 ? system.TrimStart('\n') + "\n\n" + marker : marker;

            sb.Append(NemotronHSystemMarker).Append('\n').Append(system);

            int start = hasSystem ? 1 : 0;
            for (int i = start; i < messages.Count; i++)
            {
                var msg = messages[i];
                bool isLast = i == messages.Count - 1;
                switch (msg.Role)
                {
                    case "assistant":
                    {
                        var parts = new List<string>();
                        string content = (msg.Content ?? string.Empty).Trim();
                        if (content.Length > 0)
                            parts.Add(content);
                        if (msg.ToolCalls is { Count: > 0 })
                        {
                            var calls = new List<string>(msg.ToolCalls.Count);
                            foreach (var tc in msg.ToolCalls)
                                calls.Add(SerializeToolCallVerbatim(tc));
                            parts.Add("<TOOLCALL>[" + string.Join(", ", calls) + "]</TOOLCALL>");
                        }
                        sb.Append(string.Join("\n", parts));
                        break;
                    }
                    case "tool":
                    {
                        // A turn's results go back together, as the family's one list.
                        bool prevIsTool = i > start && messages[i - 1].Role == "tool";
                        if (!prevIsTool)
                            sb.Append('\n').Append(NemotronHTurnMarker).Append("User\n<TOOL_RESPONSE>[");
                        else
                            sb.Append(", ");
                        sb.Append((msg.Content ?? string.Empty).Trim());
                        bool nextIsTool = i + 1 < messages.Count && messages[i + 1].Role == "tool";
                        if (!nextIsTool)
                        {
                            sb.Append("]</TOOL_RESPONSE>");
                            AppendNemotronHAssistantHeader(sb, isLast && addGenerationPrompt, thinkingOn);
                        }
                        break;
                    }
                    default: // user, or a later system message rendered as a user turn
                    {
                        sb.Append('\n').Append(NemotronHTurnMarker).Append("User\n");
                        sb.Append((msg.Content ?? string.Empty).Trim());
                        AppendNemotronHAssistantHeader(sb, isLast && addGenerationPrompt, thinkingOn);
                        break;
                    }
                }
            }

            return sb.ToString();
        }

        private static void AppendNemotronHAssistantHeader(StringBuilder sb, bool generationPrompt, bool thinkingOn)
        {
            sb.Append('\n').Append(NemotronHTurnMarker).Append("Assistant\n");
            if (generationPrompt)
                sb.Append(NemotronHGenerationPromptOpening(thinkingOn));
        }

        /// <summary>What the Reasoning-128K generation prompt writes after the assistant
        /// header, and a past turn does not.</summary>
        internal static string NemotronHGenerationPromptOpening(bool thinkingOn)
            => thinkingOn ? "<think>\n" : "<think></think>";

        private static void AppendNemotronUserContent(StringBuilder sb, ChatMessage msg, NemotronTemplateRules rules)
        {
            int imgCount = msg.ImagePaths?.Count ?? 0;
            int audioCount = msg.AudioPaths?.Count ?? 0;

            string textContent = msg.Content ?? string.Empty;
            if (textContent.Contains("<image>")) imgCount = 0;
            if (textContent.Contains("<so_embedding>")) audioCount = 0;

            // Both single images and video frames map onto the per-image format. Video
            // frames are passed in as imgCount frame paths from the caller.
            var media = new StringBuilder();
            if (imgCount == 1)
            {
                media.Append("<image>\n");
            }
            else if (imgCount > 1)
            {
                for (int i = 0; i < imgCount; i++)
                    media.Append(i > 0 ? " " : "").Append("<image ").Append(i + 1).Append("><image>");
                media.Append('\n');
            }

            for (int i = 0; i < audioCount; i++) media.Append("<so_embedding>\n");

            string content = media.Length > 0 ? media.Append(textContent.TrimStart('\n')).ToString() : textContent;
            sb.Append(rules.CleansTexts ? DropNemotronThinkingSwitches(content).Trim() : content);
        }

        /// <summary>Takes the /think and /no_think switches out of a text as Omni's template does; &lt;/think&gt; stays.</summary>
        private static string DropNemotronThinkingSwitches(string content)
        {
            return content
                .Replace("</think>", "<_end_think>")
                .Replace("/think", "")
                .Replace("/no_think", "")
                .Replace("<_end_think>", "</think>");
        }

        private static void AppendNemotronAssistantTurn(StringBuilder sb, ChatMessage msg, bool keepsReasoning, NemotronTemplateRules rules)
        {
            const string open = "<think>", close = "</think>";
            string content = msg.Content ?? string.Empty;
            if (!string.IsNullOrWhiteSpace(msg.Thinking))
                content = open + "\n" + msg.Thinking + (rules.ReasoningEndsOnOwnLine ? "\n" + close + "\n" : close) + content;
            else if (!content.Contains(open) && !content.Contains(close))
                content = open + close + content;

            bool hasCalls = msg.ToolCalls != null && msg.ToolCalls.Count > 0;
            int answerStart = content.LastIndexOf(close, StringComparison.Ordinal);
            if (!keepsReasoning && hasCalls)
            {
                // Unlike every other turn, this one keeps the blanks around its answer unless the texts are cleaned.
                string answer = answerStart >= 0 ? content.Substring(answerStart + close.Length)
                    : content.Substring(0, content.IndexOf(open, StringComparison.Ordinal));
                content = open + close + (rules.CleansTexts ? answer.Trim() : answer);
            }
            else
            {
                if (!keepsReasoning && answerStart >= 0 && content.Contains(open))
                    content = open + close + content.Substring(answerStart + close.Length);
                content = content.Trim();
            }

            sb.Append("<|im_start|>assistant\n").Append(content);
            if (hasCalls)
            {
                sb.Append('\n');
                foreach (var tc in msg.ToolCalls!)
                    AppendNemotronToolCall(sb, tc);
            }
            sb.Append("<|im_end|>\n");
        }

        private static void AppendNemotronToolsPreamble(StringBuilder sb, List<ToolFunction> tools)
        {
            sb.Append("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            foreach (var tool in tools)
                AppendNemotronTool(sb, tool);
            sb.Append("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n");
            sb.Append("<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n");
            sb.Append("<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n");
            sb.Append("<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        }

        /// <summary>One declared tool. The template names the usual schema keys and writes every other one of a parameter
        /// (<c>items</c>, <c>properties</c>, <c>default</c>, ...) and of the parameters' own schema as an element of its name.</summary>
        private static void AppendNemotronTool(StringBuilder sb, ToolFunction tool)
        {
            sb.Append("\n<function>\n<name>").Append(tool.Name).Append("</name>");
            if (!string.IsNullOrEmpty(tool.Description))
                sb.Append("\n<description>").Append(tool.Description.Trim()).Append("</description>");
            sb.Append("\n<parameters>");
            using JsonDocument document = JsonDocument.Parse(tool.ParametersSchemaJson ?? FlatParametersSchema(tool));
            JsonElement schema = document.RootElement;
            if (schema.ValueKind == JsonValueKind.Object)
            {
                if (schema.TryGetProperty("properties", out JsonElement properties) && properties.ValueKind == JsonValueKind.Object)
                {
                    foreach (JsonProperty property in properties.EnumerateObject())
                    {
                        sb.Append("\n<parameter>\n<name>").Append(property.Name).Append("</name>");
                        if (property.Value.ValueKind == JsonValueKind.Object)
                        {
                            if (property.Value.TryGetProperty("type", out JsonElement type))
                                sb.Append("\n<type>").Append(PythonText(type)).Append("</type>");
                            if (property.Value.TryGetProperty("description", out JsonElement description))
                                sb.Append("\n<description>").Append(PythonText(description).Trim()).Append("</description>");
                            if (property.Value.TryGetProperty("enum", out JsonElement values))
                            {
                                sb.Append("\n<enum>");
                                AppendPythonJson(sb, values);
                                sb.Append("</enum>");
                            }
                            AppendNemotronOtherKeys(sb, property.Value, "name", "type", "description", "enum");
                        }
                        sb.Append("\n</parameter>");
                    }
                }
                AppendNemotronOtherKeys(sb, schema, "type", "properties", "required");
                if (schema.TryGetProperty("required", out JsonElement required))
                {
                    sb.Append("\n<required>");
                    AppendPythonJson(sb, required);
                    sb.Append("</required>");
                }
            }
            sb.Append("\n</parameters>\n</function>");
        }

        private static void AppendNemotronOtherKeys(StringBuilder sb, JsonElement schema, params string[] written)
        {
            foreach (JsonProperty property in schema.EnumerateObject())
            {
                if (Array.IndexOf(written, property.Name) >= 0) continue;
                sb.Append("\n<").Append(property.Name).Append('>');
                AppendNemotronValue(sb, property.Value);
                sb.Append("</").Append(property.Name).Append('>');
            }
        }

        /// <summary>The parameters of a tool declared without a JSON Schema (TensorSharp's own tools), as one.</summary>
        private static string FlatParametersSchema(ToolFunction tool)
        {
            var schema = new Dictionary<string, object>
            {
                ["type"] = "object",
                ["properties"] = (tool.Parameters ?? new Dictionary<string, ToolParameter>()).ToDictionary(kv => kv.Key, kv =>
                {
                    var parameter = new Dictionary<string, object>();
                    if (!string.IsNullOrEmpty(kv.Value.Type)) parameter["type"] = kv.Value.Type;
                    if (!string.IsNullOrEmpty(kv.Value.Description)) parameter["description"] = kv.Value.Description;
                    if (kv.Value.Enum is { Count: > 0 }) parameter["enum"] = kv.Value.Enum;
                    return parameter;
                }),
            };
            if (tool.Required is { Count: > 0 }) schema["required"] = tool.Required;
            return JsonSerializer.Serialize(schema);
        }

        /// <summary>A value as the template writes it: <c>tojson</c> for an object or an array, Python's <c>str()</c> for the rest.</summary>
        private static void AppendNemotronValue(StringBuilder sb, JsonElement value)
        {
            if (value.ValueKind is JsonValueKind.Object or JsonValueKind.Array)
                AppendPythonJson(sb, value);
            else
                sb.Append(PythonText(value));
        }

        /// <summary>Python's <c>str()</c> of a parsed JSON value, as Jinja's <c>string</c> filter and <c>~</c> print it.</summary>
        private static string PythonText(JsonElement value) => value.ValueKind switch
        {
            JsonValueKind.String => value.GetString() ?? "",
            JsonValueKind.True => "True",
            JsonValueKind.False => "False",
            JsonValueKind.Number => PythonNumber(value, json: false),
            // A union type: ["number", "null"] is ['number', 'null'].
            JsonValueKind.Array => "[" + string.Join(", ", value.EnumerateArray().Select(PythonRepr)) + "]",
            JsonValueKind.Object => "{" + string.Join(", ", value.EnumerateObject().Select(p => PythonQuote(p.Name) + ": " + PythonRepr(p.Value))) + "}",
            _ => "None",
        };

        private static string PythonRepr(JsonElement value)
            => value.ValueKind == JsonValueKind.String ? PythonQuote(value.GetString() ?? "") : PythonText(value);

        private static string PythonQuote(string text)
        {
            char quote = text.Contains('\'') && !text.Contains('"') ? '"' : '\'';
            string escaped = text.Replace("\\", "\\\\").Replace("\n", "\\n").Replace("\r", "\\r").Replace("\t", "\\t");
            return quote + (quote == '\'' ? escaped.Replace("'", "\\'") : escaped) + quote;
        }

        private static void AppendNemotronToolCall(StringBuilder sb, ToolCall tc)
        {
            sb.Append("<tool_call>\n<function=").Append(tc.Name).Append(">\n");
            if (tc.Arguments != null)
            {
                foreach (var kv in tc.Arguments)
                {
                    sb.Append("<parameter=").Append(kv.Key).Append(">\n");
                    AppendNemotronValue(sb, kv.Value is JsonElement json ? json : JsonSerializer.SerializeToElement(kv.Value));
                    sb.Append("\n</parameter>\n");
                }
            }
            sb.Append("</function>\n</tool_call>\n");
        }

        /// <summary>
        /// Render Qwen3.5 template with optional image support.
        /// Matches the GGUF built-in chat template: for each image in a message,
        /// inserts <|vision_start|><|image_pad|><|vision_end|> markers.
        /// The single <|image_pad|> token is later expanded to N tokens based on image dimensions.
        /// </summary>
        public static string RenderQwen35(List<ChatMessage> messages, bool addGenerationPrompt = true,
            bool enableThinking = false, List<ToolFunction>? tools = null)
        {
            var sb = new StringBuilder();

            bool hasSystem = messages.Count > 0 && messages[0].Role == "system";
            int startIdx = 0;

            if (tools != null && tools.Count > 0)
            {
                sb.Append("<|im_start|>system\n");
                sb.Append("# Tools\n\nYou have access to the following functions:\n\n<tools>");
                foreach (var tool in tools)
                {
                    sb.Append("\n");
                    // Exactly what the GGUF template's `{{ tool | tojson }}` prints, from
                    // the same declaration dictionary the Jinja context is built from.
                    // This renderer used to pretty-print with System.Text.Json instead,
                    // so a prompt rendered here (thinking off) and one rendered by the
                    // template (thinking on) differed from the first tool onwards, and
                    // the KV cache could share nothing past that point between them.
                    sb.Append(Jinja2Template.ToJson(BuildToolDeclaration(tool)));
                }
                sb.Append("\n</tools>\n\n");
                sb.Append("If you choose to call a function ONLY reply in the following format with NO suffix:\n\n");
                sb.Append("<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n");
                sb.Append("<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n");
                sb.Append("<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n");
                sb.Append("- Required parameters MUST be specified\n");
                sb.Append("- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n");
                sb.Append("- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");

                if (hasSystem)
                {
                    string sysContent = (messages[0].Content ?? "").Trim();
                    if (sysContent.Length > 0)
                    {
                        sb.Append("\n\n");
                        sb.Append(sysContent);
                    }
                    startIdx = 1;
                }
                sb.Append("<|im_end|>\n");
            }
            else if (hasSystem)
            {
                sb.Append($"<|im_start|>system\n{(messages[0].Content ?? "").Trim()}<|im_end|>\n");
                startIdx = 1;
            }

            for (int mi = startIdx; mi < messages.Count; mi++)
            {
                var msg = messages[mi];
                bool lastMessage = mi == messages.Count - 1;
                bool prefill = lastMessage && msg.Role == "assistant";

                if (msg.Role == "assistant")
                {
                    sb.Append("<|im_start|>assistant\n");
                    var (reasoningContent, content) = SplitQwen35AssistantContent(msg);
                    if (!enableThinking || !string.IsNullOrEmpty(reasoningContent))
                    {
                        sb.Append("<think>\n");
                        if (!string.IsNullOrEmpty(reasoningContent))
                            sb.Append(reasoningContent);
                        sb.Append("\n</think>\n\n");
                    }

                    if (msg.ToolCalls != null && msg.ToolCalls.Count > 0)
                    {
                        if (!string.IsNullOrEmpty(content))
                            sb.Append(content);
                        for (int j = 0; j < msg.ToolCalls.Count; j++)
                        {
                            var tc = msg.ToolCalls[j];
                            if (j == 0 && !string.IsNullOrWhiteSpace(content))
                                sb.Append("\n\n");
                            else if (j > 0)
                                sb.Append("\n");
                            sb.Append($"<tool_call>\n<function={tc.Name}>\n");
                            if (tc.Arguments != null)
                            {
                                foreach (var kv in tc.Arguments)
                                {
                                    sb.Append($"<parameter={kv.Key}>\n");
                                    sb.Append(FormatQwen35ToolCallArg(kv.Value));
                                    sb.Append("\n</parameter>\n");
                                }
                            }
                            sb.Append("</function>\n</tool_call>");
                        }
                    }
                    else
                    {
                        sb.Append(content);
                    }
                    if (!prefill)
                        sb.Append("<|im_end|>\n");
                }
                else if (msg.Role == "tool")
                {
                    bool isFirstTool = mi == startIdx || messages[mi - 1].Role != "tool";
                    bool isLastTool = mi == messages.Count - 1 || messages[mi + 1].Role != "tool";
                    if (isFirstTool)
                        sb.Append("<|im_start|>user");
                    sb.Append("\n<tool_response>\n");
                    AppendPictures(msg);
                    sb.Append($"{(msg.Content ?? "").Trim()}\n</tool_response>");
                    if (isLastTool)
                        sb.Append("<|im_end|>\n");
                }
                else
                {
                    sb.Append($"<|im_start|>{msg.Role}\n");
                    AppendPictures(msg);
                    AppendSophonAudioPlaceholders(msg, sb);
                    sb.Append($"{(msg.Content ?? "").Trim()}<|im_end|>\n");
                }

                if (lastMessage && !prefill)
                {
                    sb.Append("<|im_start|>assistant\n");
                    if (enableThinking)
                        sb.Append("<think>\n");
                    else
                        sb.Append("<think>\n\n</think>\n\n");
                }
            }
            return sb.ToString();

            void AppendPictures(ChatMessage message)
            {
                for (int i = 0; i < (message.ImagePaths?.Count ?? 0); i++)
                    sb.Append("<|vision_start|><|image_pad|><|vision_end|>");
            }
        }

        private static (string reasoningContent, string content) SplitQwen35AssistantContent(ChatMessage msg)
        {
            string content = msg?.Content ?? "";
            string reasoningContent = msg?.Thinking ?? "";

            if (!string.IsNullOrEmpty(reasoningContent))
                return (reasoningContent.Trim(), content);

            int closeIdx = content.IndexOf("</think>", StringComparison.Ordinal);
            if (closeIdx < 0)
                return ("", content);

            int openIdx = content.LastIndexOf("<think>", closeIdx, StringComparison.Ordinal);
            if (openIdx < 0)
                return ("", content);

            int reasoningStart = openIdx + "<think>".Length;
            reasoningContent = content.Substring(reasoningStart, closeIdx - reasoningStart).Trim();
            content = content.Substring(closeIdx + "</think>".Length).TrimStart('\r', '\n');
            return (reasoningContent, content);
        }

        /// <summary>
        /// The parameters whose own JSON Schema says more than a flat <see cref="ToolParameter"/> holds (an
        /// array's <c>items</c>, an object's <c>properties</c>, a union <c>type</c>, a <c>default</c>, ...), each
        /// as that schema, read from the tool's original one (<see cref="ToolFunction.ParametersSchemaJson"/>).
        /// Without it a nested argument reached the model as a bare <c>"type": "array"</c> and the model had to
        /// guess the fields inside: an MCP memory server's <c>create_entities</c> wants entities of
        /// <c>name</c>, <c>entityType</c> and <c>observations</c>, and Gemma 4 sent <c>name</c> and <c>type</c>
        /// eight times over. Null when every parameter is flat, so a flat tool is declared as before.
        /// </summary>
        internal static Dictionary<string, object?>? RichPropertySchemas(ToolFunction tool)
        {
            if (string.IsNullOrEmpty(tool.ParametersSchemaJson))
                return null;
            try
            {
                using JsonDocument schema = JsonDocument.Parse(tool.ParametersSchemaJson);
                if (schema.RootElement.ValueKind != JsonValueKind.Object
                    || !schema.RootElement.TryGetProperty("properties", out JsonElement properties)
                    || properties.ValueKind != JsonValueKind.Object)
                    return null;
                Dictionary<string, object?>? rich = null;
                foreach (JsonProperty property in properties.EnumerateObject())
                {
                    if (property.Value.ValueKind != JsonValueKind.Object)
                        continue;
                    bool flat = property.Value.EnumerateObject().All(key => key.Name switch
                    {
                        "type" => key.Value.ValueKind == JsonValueKind.String,
                        "description" => key.Value.ValueKind == JsonValueKind.String,
                        "enum" => key.Value.ValueKind == JsonValueKind.Array
                            && key.Value.EnumerateArray().All(item => item.ValueKind == JsonValueKind.String),
                        _ => false,
                    });
                    if (!flat)
                        (rich ??= new Dictionary<string, object?>())[property.Name] = ChatMlOutputParser.JsonElementToObject(property.Value);
                }
                return rich;
            }
            catch (JsonException)
            {
                return null;
            }
        }

        /// <summary>
        /// The OpenAI-shaped declaration of one tool, as the Jinja context hands it to a
        /// GGUF template and as the hardcoded renderers print it. One builder, so a
        /// template path and a hardcoded path cannot describe the same tool differently.
        /// </summary>
        internal static Dictionary<string, object> BuildToolDeclaration(ToolFunction t)
        {
            var props = new Dictionary<string, object>();
            Dictionary<string, object?>? rich = RichPropertySchemas(t);
            if (t.Parameters != null)
            {
                foreach (var kv in t.Parameters)
                {
                    if (rich != null && rich.TryGetValue(kv.Key, out object? full) && full != null)
                    {
                        props[kv.Key] = full;
                        continue;
                    }
                    var pDict = new Dictionary<string, object> { ["type"] = kv.Value.Type ?? "string" };
                    if (!string.IsNullOrEmpty(kv.Value.Description))
                        pDict["description"] = kv.Value.Description;
                    if (kv.Value.Enum != null && kv.Value.Enum.Count > 0)
                        pDict["enum"] = new List<object>(kv.Value.Enum.Select(e => (object)e));
                    props[kv.Key] = pDict;
                }
            }

            var paramsDict = new Dictionary<string, object>
            {
                ["type"] = "object",
                ["properties"] = props,
                // An empty required list means every parameter is optional.
                // Inventing required properties prevents calls such as wait_agent().
                ["required"] = t.Required?.Select(r => (object)r).ToList() ?? new List<object>(),
            };

            return new Dictionary<string, object>
            {
                ["type"] = "function",
                ["function"] = new Dictionary<string, object>
                {
                    ["name"] = t.Name,
                    ["description"] = t.Description ?? "",
                    ["parameters"] = paramsDict
                }
            };
        }

        private static string FormatQwen35ToolCallArg(object? value)
        {
            if (value is string s) return s;
            if (value is bool b) return b.ToString().ToLowerInvariant();
            if (value is Dictionary<string, object> || value is List<object>)
                return JsonSerializer.Serialize(value);
            return value?.ToString() ?? "null";
        }

        /// <summary>
        /// Render a chat prompt using the model's built-in GGUF template if available,
        /// otherwise fall back to hardcoded architecture-specific templates.
        /// Multimodal tokens (image/audio/video) are injected into message content
        /// before rendering so both Jinja2 and hardcoded paths produce correct output.
        /// </summary>
        public static string RenderFromGgufTemplate(string template, List<ChatMessage> messages,
            bool addGenerationPrompt = true, string? architecture = null,
            List<ToolFunction>? tools = null, bool enableThinking = false,
            string? reasoningEffort = null)
        {
            // Several families ship a template built on Jinja features the lightweight
            // engine renders inconsistently (recursive macros, namespaces, tojson, dict
            // walkers), and their formats are simple enough to render directly. Which
            // ones, and under what condition, is declared once per family in
            // ChatProtocolRegistry rather than as a chain of name comparisons here.
            var protocol = ChatProtocolRegistry.For(architecture);
            // The request's level as this family's template reads it (ChatProtocol.TemplateReasoningEffort).
            reasoningEffort = protocol?.TemplateReasoningEffort != null
                ? protocol.TemplateReasoningEffort(reasoningEffort, enableThinking, template)
                : protocol?.RendersXHighEffort == true ? reasoningEffort : ReasoningEffort.Collapse(reasoningEffort);
            // A developer message is a system message to every renderer that gives the
            // role no meaning of its own (see MapDeveloperRoleToSystem).
            List<ChatMessage> hardcodedMessages = protocol?.RendersDeveloperRole == true
                ? messages : MapDeveloperRoleToSystem(messages);
            // An operator's --chat-template-file is rendered as given; see IsOperatorTemplate.
            if (protocol?.PreferOwnRenderer != null && !IsOperatorTemplate(template)
                && protocol.PreferOwnRenderer(new ChatRenderRequest(
                    messages, addGenerationPrompt, architecture, tools, enableThinking, reasoningEffort, template)))
            {
                return RenderHardcoded(hardcodedMessages, addGenerationPrompt, architecture, tools, enableThinking, reasoningEffort, template);
            }

            if (!string.IsNullOrWhiteSpace(template))
            {
                try
                {
                    List<ChatMessage> templateMessages = TemplateNamesDeveloperRole(template)
                        ? messages : MapDeveloperRoleToSystem(messages);
                    // Spark and Glimmer 1.5 escape control tokens in caller text. Keep
                    // media as typed content parts so real image placeholders are
                    // produced by the template, while literal markers in text remain
                    // escaped.
                    var preprocessed = protocol?.TemplateEscapesControlTokens == true
                        ? templateMessages : InjectMultimodalTokens(templateMessages, architecture);
                    string effectiveTemplate = EnableGemma4CachedToolReasoningReplay(
                        template, preprocessed, architecture);
                    var jinja = GetParsedTemplate(effectiveTemplate);
                    var context = BuildJinja2Context(
                        preprocessed, addGenerationPrompt, tools, enableThinking, architecture, reasoningEffort);
                    string result = jinja.Render(context, out IReadOnlyList<string> raised);
                    if (protocol?.PlaceToolResultMedia != null)
                        result = protocol.PlaceToolResultMedia(result);
                    // A render with no user turn is this host's own instruction-only probe
                    // (the shared-prefix boundary, ChatGenerationPipeline.ComputeSharedPrefixTokens),
                    // which templates answer with "No user query found" and which wants exactly
                    // the instructions they rendered before it. Only a conversation can lose a part.
                    if (raised.Count > 0 && messages.Exists(m => m?.Role == "user"))
                        WarnTemplateRaisedOnce(architecture, raised);
                    // Gemma's generation boundary is part of its published template:
                    // preserve its newline and any channel prefix exactly. Adding an
                    // empty thought block can make E4B continue unmarked reasoning.
                    if ((architecture != "gemma4" && protocol?.KeepsGenerationPromptWhitespace != true) || !addGenerationPrompt)
                        result = result.TrimEnd();
                    if (result.Length > 0)
                    {
                        // Defensive correctness guard: a lightweight Jinja engine that
                        // cannot fully evaluate a feature the template relies on can
                        // SILENTLY render an empty body for a message — most insidiously
                        // when the template captures a message into a block-form
                        // {% set captured %}...{% endset %} (as the Gemma 4 template does
                        // for every message's content). When that capture mis-renders, the
                        // user's question is dropped from the prompt entirely and the model
                        // generates text unrelated to the prompt. Detect that here and fall
                        // back to the hardcoded template, which always emits message content.
                        if (!RenderedContainsLastUserText(result, messages, protocol?.TemplateEscapesControlTokens == true))
                        {
                            WarnTemplateFallbackOnce(architecture, "dropped-user-message",
                                "the rendered prompt dropped the last user message (lightweight-Jinja-engine guard).");
                        }
                        else
                        {
                            result = StripReasoningEndSentinel(result);
                            if (IsQwen35Family(architecture) && addGenerationPrompt)
                                result = enableThinking
                                    ? EnsureQwen35ThinkOpen(result)
                                    : EnsureQwen35ThinkClosed(result);
                            // Raon's template ends "<think>\n" / "<think></think>\n\n"; restore what TrimEnd took.
                            if (architecture == "raon1nano" && addGenerationPrompt
                                && protocol?.AssistantGenerationSuffix?.Invoke(enableThinking) is { Length: > 0 } raonSuffix
                                && result.EndsWith(raonSuffix.TrimEnd(), StringComparison.Ordinal))
                                result += raonSuffix.Substring(raonSuffix.TrimEnd().Length);
                            // Some routed templates ignore enable_thinking and leave
                            // the recipient open, allowing a supposedly final answer to
                            // start another long self/reasoning message. Complete the
                            // protocol's answer header only when no tools or reasoning
                            // are requested and the template left that exact boundary.
                            if (addGenerationPrompt && !enableThinking && tools is not { Count: > 0 }
                                && protocol?.DirectAnswerGenerationSuffix is { Length: > 0 } answerSuffix
                                && protocol.TemplateAssistantHeaderAnchor is { Length: > 0 } assistantAnchor
                                && result.EndsWith(assistantAnchor, StringComparison.Ordinal))
                                result += answerSuffix;
                            Console.Error.WriteLine($"[ChatTemplate] Jinja2 rendering succeeded for '{architecture}', prompt length={result.Length}");
                            return result;
                        }
                    }
                }
                catch (Exception ex)
                {
                    WarnTemplateFallbackOnce(architecture, "jinja-error",
                        $"Jinja2 rendering threw {ex.GetType().Name}: {ex.Message}.");
                }
            }

            Console.Error.WriteLine($"[ChatTemplate] Using hardcoded template for '{architecture}'");
            return RenderHardcoded(hardcodedMessages, addGenerationPrompt, architecture, tools, enableThinking, reasoningEffort, template);
        }

        /// <summary>
        /// Whether a model's prompt shows a picture in a tool's result: whether its template, or the renderer used in its
        /// place, writes a placeholder for one in a <c>tool</c> message. Found by rendering a small conversation with and
        /// without a picture, so that it holds for every release's template and for an operator's own. A picture without a
        /// placeholder would be encoded and thrown away.
        /// </summary>
        public static bool ShowsToolResultPictures(string? template, string? architecture)
        {
            return Render(["picture.png"]) != Render(null);

            string Render(List<string>? pictures) => RenderFromGgufTemplate(template ?? string.Empty,
            [
                new() { Role = "user", Content = "Look at the window." },
                new() { Role = "assistant", ToolCalls = [new() { Id = "call_1", Name = "look", Arguments = new() }] },
                new() { Role = "tool", Content = "Done.", ToolCallId = "call_1", ImagePaths = pictures },
            ], architecture: architecture, tools: [new() { Name = "look", Description = "Looks.", Parameters = new() }]);
        }

        // Parsing depends on the exact effective template, including the optional
        // replay hook, but never on messages/tools/thinking. Only the AST is shared;
        // each Render builds a fresh context, including its namespaces and macros.
        // Bound both count and source size because model reloads/custom templates
        // can otherwise retain arbitrarily many parsed templates for the host's life.
        private static readonly object ParsedTemplateGate = new();
        private static readonly Dictionary<string, Jinja2Template> ParsedTemplates = new(StringComparer.Ordinal);
        private static readonly Queue<string> ParsedTemplateOrder = new();
        private static int ParsedTemplateCharacters;
        private const int MaxParsedTemplates = 16;
        private const int MaxParsedTemplateCharacters = 1024 * 1024;

        private static Jinja2Template GetParsedTemplate(string template)
        {
            lock (ParsedTemplateGate)
            {
                if (ParsedTemplates.TryGetValue(template, out Jinja2Template? cached))
                    return cached;
            }
            // Parsing and rendering do not hold the shared lock. Invalid templates
            // still take the existing per-call fallback path and are not cached.
            var parsed = new Jinja2Template(template);
            if (template.Length > MaxParsedTemplateCharacters) return parsed;
            lock (ParsedTemplateGate)
            {
                if (ParsedTemplates.TryGetValue(template, out Jinja2Template? cached))
                    return cached;
                while (ParsedTemplateOrder.Count >= MaxParsedTemplates
                    || ParsedTemplateCharacters + template.Length > MaxParsedTemplateCharacters)
                {
                    string oldest = ParsedTemplateOrder.Dequeue();
                    ParsedTemplates.Remove(oldest);
                    ParsedTemplateCharacters -= oldest.Length;
                }
                ParsedTemplates.Add(template, parsed);
                ParsedTemplateOrder.Enqueue(template);
                ParsedTemplateCharacters += template.Length;
            }
            return parsed;
        }

        // (architecture, reason-kind) pairs whose Jinja→hardcoded fallback has
        // already been reported, so the per-request render path warns once
        // instead of per prompt. ChatTemplate is a static class reachable from
        // the CLI, server, and tests with no ILogger to inject — routing this
        // through Microsoft.Extensions.Logging would mean replumbing every
        // RenderFromGgufTemplate call site — so Console.Error is the channel.
        private static readonly HashSet<string> TemplateFallbackReported = new(StringComparer.Ordinal);

        private static void WarnTemplateFallbackOnce(string? architecture, string kind, string detail)
        {
            lock (TemplateFallbackReported)
            {
                if (!TemplateFallbackReported.Add($"{architecture}|{kind}")) return;
            }
            Console.Error.WriteLine(
                $"[ChatTemplate] The model's GGUF Jinja chat template for '{architecture}' was abandoned: {detail} " +
                "Affected requests render with the built-in hardcoded template instead; prompt formatting may " +
                "differ from the model's shipped template. Reported once per architecture.");
        }

        /// <summary>
        /// Report a <c>raise_exception</c> the template reached. The engine renders on
        /// past it, so whatever the template refused (a message role it does not know, a
        /// system message after the first turn ...) is missing from the prompt; say so
        /// once per architecture and message instead of never.
        /// </summary>
        private static void WarnTemplateRaisedOnce(string? architecture, IReadOnlyList<string> raised)
        {
            foreach (string message in raised)
            {
                lock (TemplateFallbackReported)
                {
                    if (!TemplateFallbackReported.Add($"{architecture}|raise|{message}")) continue;
                }
                Console.Error.WriteLine(
                    $"[ChatTemplate] The chat template for '{architecture}' raised \"{message}\" while rendering a " +
                    "prompt. The render continued past it, so the part of the conversation the template refused is " +
                    "missing from the prompt. Reported once per architecture and message.");
            }
        }

        /// <summary>
        /// Verify the rendered prompt still contains the most recent user message's
        /// text. Every supported chat template emits a user message's content
        /// verbatim (at most trimmed), so a missing substring means the renderer
        /// dropped the user's question — see the call site for why that matters.
        /// Returns true (i.e. "looks fine") when there is no user text to verify
        /// (e.g. an image-only turn).
        /// </summary>
        private static bool RenderedContainsLastUserText(string rendered, List<ChatMessage> messages,
            bool escapeMuseControlTokens = false)
        {
            if (messages == null)
                return true;

            string? lastUserText = null;
            for (int i = messages.Count - 1; i >= 0; i--)
            {
                if (messages[i] != null && messages[i].Role == "user")
                {
                    lastUserText = messages[i].Content;
                    break;
                }
            }

            string needle = NormalizeNewlines(lastUserText).Trim();
            if (escapeMuseControlTokens)
                needle = needle.Replace("<|", "< |", StringComparison.Ordinal)
                    .Replace("<image>", "< image>", StringComparison.Ordinal)
                    .Replace("<video>", "< video>", StringComparison.Ordinal)
                    .Replace("<audio>", "< audio>", StringComparison.Ordinal);
            if (needle.Length == 0)
                return true;

            return NormalizeNewlines(rendered).Contains(needle, StringComparison.Ordinal);
        }

        private static string NormalizeNewlines(string? s)
        {
            if (string.IsNullOrEmpty(s))
                return string.Empty;
            return s.Replace("\r\n", "\n").Replace('\r', '\n');
        }

        private static string RenderHardcoded(List<ChatMessage> messages,
            bool addGenerationPrompt, string? architecture,
            List<ToolFunction>? tools = null, bool enableThinking = false,
            string? reasoningEffort = null, string? ggufTemplate = null)
        {
            var request = new ChatRenderRequest(messages, addGenerationPrompt, architecture, tools, enableThinking, reasoningEffort, ggufTemplate);
            var render = ChatProtocolRegistry.For(architecture)?.Render;

            // No purpose-built renderer: generic ChatML, which is also what an
            // unrecognised architecture gets.
            return render != null
                ? render(request)
                : RenderChatMl(messages, addGenerationPrompt, tools, enableThinking);
        }

        private const string GlmToolsHeader =
            "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";

        private const string GlmToolsFooter =
            "</tools>\n\nFor each function call, output the function name and arguments within the following " +
            "XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}" +
            "</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>";

        /// <summary>
        /// GLM-5.x (glm-dsa) chat format, mirroring the template shipped in the
        /// GGUF:
        /// <code>
        /// [gMASK]&lt;sop&gt;[&lt;|system|&gt;Reasoning Effort: Max][tools block]
        /// &lt;|user|&gt;...&lt;|assistant|&gt;&lt;think&gt;...&lt;/think&gt;...
        /// &lt;|observation|&gt;&lt;tool_response&gt;...&lt;/tool_response&gt;
        /// </code>
        /// <para>The reasoning-effort system line is what turns thinking ON for this
        /// family: the template emits it whenever thinking is not explicitly
        /// disabled, and the generation prompt then opens a <c>&lt;think&gt;</c>
        /// block the model is expected to close itself. With thinking off the
        /// prompt closes the block immediately (<c>&lt;think&gt;&lt;/think&gt;</c>)
        /// so the model answers directly.</para>
        /// <para>Past-turn reasoning is dropped, matching the template's default
        /// (<c>clear_thinking</c>): only the turn currently being generated keeps
        /// its reasoning.</para>
        /// </summary>
        public static string RenderGlmDsa(List<ChatMessage> messages, bool addGenerationPrompt = true,
            bool enableThinking = false, List<ToolFunction>? tools = null)
        {
            var sb = new StringBuilder();
            sb.Append("[gMASK]<sop>");

            if (enableThinking)
                sb.Append("<|system|>Reasoning Effort: Max");

            if (tools != null && tools.Count > 0)
            {
                sb.Append(GlmToolsHeader);
                foreach (var tool in tools)
                    sb.Append(ToolFunctionToJson(tool)).Append('\n');
                sb.Append(GlmToolsFooter);
            }

            bool prevWasTool = false;
            foreach (var m in messages)
            {
                switch (m.Role)
                {
                    case "system":
                        sb.Append("<|system|>").Append(m.Content ?? "");
                        prevWasTool = false;
                        break;
                    case "user":
                    case "developer":
                        sb.Append("<|user|>").Append(m.Content ?? "");
                        prevWasTool = false;
                        break;
                    case "tool":
                        // One <|observation|> opens a RUN of tool results.
                        if (!prevWasTool)
                            sb.Append("<|observation|>");
                        sb.Append("<tool_response>").Append(m.Content ?? "").Append("</tool_response>");
                        prevWasTool = true;
                        break;
                    case "assistant":
                    {
                        sb.Append("<|assistant|>\n");
                        string content = m.Content ?? string.Empty;
                        int close = content.IndexOf("</think>", StringComparison.Ordinal);
                        if (close >= 0)
                        {
                            // Historical reasoning is dropped; the empty block is
                            // still emitted because the model was trained on it.
                            content = content.Substring(close + "</think>".Length);
                        }
                        sb.Append("<think></think>");
                        content = content.Trim();
                        if (content.Length > 0)
                            sb.Append(content);
                        prevWasTool = false;
                        break;
                    }
                }
            }

            if (addGenerationPrompt)
                sb.Append("<|assistant|>").Append(enableThinking ? "<think>" : "<think></think>");

            return sb.ToString();
        }

        /// <summary>
        /// The <c>reasoning_effort</c> GLM-5.3 Flash's template reads (<see cref="ChatProtocol.TemplateReasoningEffort"/>).
        /// Its levels are Low, High and Max, and it renders every value but low and high as Max, its default. OpenAI's
        /// <c>xhigh</c>, the level above high, is therefore Max; it used to collapse to high, as on the templates whose
        /// top level is high. Medium renders Max as it always did, and an absent level stays undefined.
        /// </summary>
        public static string? Glm5NextTemplateReasoningEffort(string? level, bool enableThinking, string? template)
            => level?.Trim().ToLowerInvariant() switch
            {
                null or "" => null,
                ReasoningEffort.Low => ReasoningEffort.Low,
                ReasoningEffort.High => ReasoningEffort.High,
                _ => "max",
            };

        /// <summary>
        /// GLM-5.3-Flash (glm5next) chat format, mirroring the template shipped in
        /// the GGUF. Differences from GLM-5.2:
        /// <list type="bullet">
        /// <item>The reasoning-effort system line is ALWAYS emitted (the template
        /// defaults <c>reasoning_effort</c> to <c>max</c>); this family has no
        /// thinking-off prompt shape: the generation prompt ALWAYS ends with an open
        /// <c>&lt;think&gt;</c>, whatever <paramref name="enableThinking"/> says. The
        /// glm5next output parser relies on that (it starts inside the reasoning block
        /// under think:false too), so closing the block here would turn every
        /// think:false answer into hidden reasoning when this fallback renders.</item>
        /// <item><c>clear_thinking</c> defaults to FALSE: historical assistant
        /// turns KEEP their reasoning when the message still carries it.</item>
        /// <item>No newline after the <c>&lt;|assistant|&gt;</c> tag.</item>
        /// </list>
        /// </summary>
        public static string RenderGlm5Next(List<ChatMessage> messages, bool addGenerationPrompt = true,
            bool enableThinking = true, List<ToolFunction>? tools = null, string? reasoningEffort = null)
        {
            var sb = new StringBuilder();
            sb.Append("[gMASK]<sop>");
            // The published template supports low/high and maps every other
            // value (including medium or an omitted value) to max.
            string effort = reasoningEffort?.Trim().ToLowerInvariant() switch
            {
                "low" => "Low",
                "high" => "High",
                _ => "Max",
            };
            sb.Append("<|system|>Reasoning Effort: ").Append(effort);

            if (tools != null && tools.Count > 0)
            {
                sb.Append(GlmToolsHeader);
                foreach (var tool in tools)
                    sb.Append(ToolFunctionToJson(tool)).Append('\n');
                sb.Append(GlmToolsFooter);
            }

            bool prevWasTool = false;
            foreach (var m in messages)
            {
                switch (m.Role)
                {
                    case "system":
                        sb.Append("<|system|>").Append(m.Content ?? "");
                        prevWasTool = false;
                        break;
                    case "user":
                    case "developer":
                        sb.Append("<|user|>").Append(m.Content ?? "");
                        prevWasTool = false;
                        break;
                    case "tool":
                        // One <|observation|> opens a RUN of tool results.
                        if (!prevWasTool)
                            sb.Append("<|observation|>");
                        sb.Append("<tool_response>").Append(m.Content ?? "").Append("</tool_response>");
                        prevWasTool = true;
                        break;
                    case "assistant":
                    {
                        sb.Append("<|assistant|>");
                        string content = m.Content ?? string.Empty;
                        int open = content.IndexOf("<think>", StringComparison.Ordinal);
                        int close = content.IndexOf("</think>", StringComparison.Ordinal);
                        if (close >= 0)
                        {
                            // clear_thinking defaults false: past reasoning stays.
                            string reasoning = content.Substring(
                                open >= 0 ? open + "<think>".Length : 0,
                                (close) - (open >= 0 ? open + "<think>".Length : 0));
                            sb.Append("<think>").Append(reasoning).Append("</think>");
                            content = content.Substring(close + "</think>".Length);
                        }
                        else
                        {
                            sb.Append("<think></think>");
                        }
                        content = content.Trim();
                        if (content.Length > 0)
                            sb.Append(content);
                        prevWasTool = false;
                        break;
                    }
                }
            }

            if (addGenerationPrompt)
                sb.Append("<|assistant|><think>");

            return sb.ToString();
        }

        /// <summary>The tool's JSON schema, in the shape the template's
        /// `tool['function'] | tojson` produces.</summary>
        private static string ToolFunctionToJson(ToolFunction tool)
        {
            var fn = new Dictionary<string, object?> { ["name"] = tool.Name };
            if (!string.IsNullOrEmpty(tool.Description))
                fn["description"] = tool.Description;

            var props = new Dictionary<string, object?>();
            Dictionary<string, object?>? rich = RichPropertySchemas(tool);
            foreach (var kv in tool.Parameters ?? new Dictionary<string, ToolParameter>())
            {
                if (rich != null && rich.TryGetValue(kv.Key, out object? full) && full != null)
                {
                    props[kv.Key] = full;
                    continue;
                }
                var p = new Dictionary<string, object?> { ["type"] = kv.Value.Type ?? "string" };
                if (!string.IsNullOrEmpty(kv.Value.Description))
                    p["description"] = kv.Value.Description;
                if (kv.Value.Enum != null && kv.Value.Enum.Count > 0)
                    p["enum"] = kv.Value.Enum;
                props[kv.Key] = p;
            }

            fn["parameters"] = new Dictionary<string, object?>
            {
                ["type"] = "object",
                ["properties"] = props,
                ["required"] = tool.Required ?? new List<string>(),
            };
            return JsonSerializer.Serialize(fn);
        }

        /// <summary>
        /// True for Qwen4's template (Qwen4-35B-A3B, GGUF <c>qwen4exp</c>): its system turn opens with
        /// <c>Reasoning effort is set to {effort}.</c> and it frames reasoning compactly (<c>&lt;think&gt;</c> /
        /// <c>&lt;think&gt;&lt;/think&gt;</c>). Qwen3.8 Flash Next's template, the same architecture, does not.
        /// </summary>
        public static bool IsQwen4Template(string? template)
            => template != null
               && template.Contains("'Reasoning effort is set to ' + effort", StringComparison.Ordinal)
               && template.Contains("'<|im_start|>tool\\n'", StringComparison.Ordinal);

        /// <summary>
        /// The <c>reasoning_effort</c> a qwen4exp template reads (<see cref="ChatProtocol.TemplateReasoningEffort"/>).
        /// Qwen4's accepts xhigh / high / low / off and raises on anything else, and on a level that contradicts
        /// <c>enable_thinking</c>: with thinking off it gets none (it renders <c>off</c> itself), with thinking on
        /// <c>medium</c> reads as its default <c>high</c> and the others as they are. Flash Next's reads xhigh /
        /// medium / low (high as xhigh), so the level passes as it is.
        /// </summary>
        public static string? Qwen4ExpTemplateReasoningEffort(string? level, bool enableThinking, string? template)
        {
            if (!IsQwen4Template(template))
                return level;
            if (!enableThinking)
                return null;
            return level?.Trim().ToLowerInvariant() switch
            {
                ReasoningEffort.Low => ReasoningEffort.Low,
                ReasoningEffort.XHigh => ReasoningEffort.XHigh,
                null or "" => null,
                _ => ReasoningEffort.High,
            };
        }

        /// <summary>
        /// What a Qwen3 template writes of the reply behind the assistant's header: with thinking on nothing, as the model opens its
        /// block itself, and with it off an empty block. A Thinking release's template opens the block for the model, whatever the
        /// request asks for (<c>&lt;|im_start|&gt;assistant\n&lt;think&gt;\n</c>), and some fine-tunes' with thinking on.
        /// </summary>
        public static string? Qwen3GenerationSuffix(bool thinking, string? template)
            => (thinking ? OpensThinkingBlock(template) : AlwaysOpensThinkingBlock(template)) ? "<think>\n"
                : thinking ? null : "<think>\n\n</think>\n\n";

        /// <summary>Whether a ChatML template's generation prompt can end inside a reasoning block (one it does not close at once).</summary>
        public static bool OpensThinkingBlock(string? template)
        {
            const string open = "<think>";
            ReadOnlySpan<char> part = GenerationPart(template);
            for (int at; (at = part.IndexOf(open, StringComparison.Ordinal)) >= 0;)
            {
                part = part[(at + open.Length)..];
                // The template's source has its line breaks as \n in a string, or as they are.
                if (!part.TrimStart("\\n\r\n ").StartsWith("</think>", StringComparison.Ordinal)) return true;
            }
            return false;
        }

        /// <summary><see cref="OpensThinkingBlock"/>, with thinking off as well: the template does not ask there.</summary>
        public static bool AlwaysOpensThinkingBlock(string? template)
            => OpensThinkingBlock(template) && !GenerationPart(template).Contains("enable_thinking", StringComparison.Ordinal);

        /// <summary>A template's text from where it last asks for a generation prompt.</summary>
        private static ReadOnlySpan<char> GenerationPart(string? template)
        {
            int at = template == null ? -1 : template.LastIndexOf("add_generation_prompt", StringComparison.Ordinal);
            return at < 0 ? default : template.AsSpan(at);
        }

        private static bool IsQwen35Family(string? architecture)
        {
            // Not Qwen3-VL (qwen3vl, qwen3vlmoe): its templates frame reasoning differently (see its ChatProtocol).
            return architecture == "qwen35" ||
                   architecture == "qwen35moe" ||
                   architecture == "qwen3next";
        }

        /// <summary>
        /// A private-use marker for where a re-rendered reasoning block ends, so the
        /// template's own closing newline can be taken back off. Never appears in text a
        /// model or a user can write.
        /// </summary>
        internal const string ReasoningEndSentinel = "\uE000TS_REASONING_END\uE000";

        // The canonical Gemma 4 template only emits an assistant tool round's
        // `reasoning` when that round follows the LAST user message. That is right for
        // ordinary serialized history, but not for TensorSharp's host-cached transcript:
        // after the user sends the next turn, the previously generated tool round is now
        // before the last user even though its exact thought-channel tokens are still in
        // the live KV cache. Mark only those cached rounds and let them bypass the
        // last-user gate. Keeping `tool_calls` in the condition and on the message is
        // essential: the same canonical template uses it to fold the following tool
        // result into this model turn.
        private const string Gemma4CachedToolReasoningMarker =
            "_tensorsharp_cached_tool_reasoning";
        private const string Gemma4RawToolCallReplayMarker =
            "_tensorsharp_raw_tool_call_replay";
        private const string Gemma4CurrentTurnReasoningCondition =
            "thinking_text and loop.index0 > ns_turn.last_user_idx and message.get('tool_calls')";
        private const string Gemma4ToolCallsBranch =
            "{%- if message['tool_calls'] -%}";
        private const string Gemma4ToolResponseMacro =
            "{%- macro format_tool_response_block(tool_name, response) -%}";
        private const string Gemma4MessageStateNamespace =
            "{%- set ns = namespace(prev_message_type=None) -%}";
        private const string Gemma4ToolCallStateAssignment =
            "{%- set ns.prev_message_type = 'tool_call' -%}";
        private const string Gemma4LoopMessagesIteration =
            "{%- for message in loop_messages -%}";
        private const string Gemma4NonToolBranch =
            "{%- if message['role'] != 'tool' -%}";
        private const string Gemma4ForwardToolCallBranch =
            "{%- elif message.get('tool_calls') -%}";
        private const string Gemma4ForwardToolResultScan =
            "{%- for k in range(loop.index0 + 1, loop_messages | length) -%}";
        private const string Gemma4CachedToolReasoningCondition =
            "thinking_text and (loop.index0 > ns_turn.last_user_idx or " +
            "message.get('" + Gemma4CachedToolReasoningMarker + "')) and " +
            "message.get('tool_calls')";
        private const string Gemma4RawToolReplayBranch =
            "{%- if message.get('" + Gemma4RawToolCallReplayMarker + "') -%}" +
            "{{- message.get('" + Gemma4RawToolCallReplayMarker + "') -}}" +
            "{%- set ns.prev_message_type = 'tool_call' -%}" +
            "{%- elif message['tool_calls'] -%}";

        // The second generation of the Gemma 4 template (shipped with the E2B/E4B
        // GGUFs of mid-2026). Same structure, three differences that the recognizer
        // has to know: the tool-call branch reads `message.get('tool_calls')`, the
        // per-message state namespace carries a second field, and the reasoning gate
        // has its own `preserve_thinking` switch for tool-call turns —
        //   thinking_gate = (loop.index0 > ns_turn.last_user_idx)
        //                   or (preserve_thinking and message.get('tool_calls'))
        // which is exactly the cached-round bypass the first generation had to be
        // patched for. Without recognizing it, every agentic turn on these models
        // re-prefilled the whole conversation at its first tool call: the raw round
        // could not be replayed, and the structural re-render dropped the empty thought
        // block the generation prompt had put in front of the call.
        private const string Gemma4V2ToolCallsBranch =
            "{%- if message.get('tool_calls') -%}";
        private const string Gemma4V2MessageStateNamespace =
            "{%- set ns = namespace(prev_message_type=None, prev_non_tool_role=None) -%}";
        private const string Gemma4V2CurrentTurnReasoningGate =
            "(preserve_thinking and message.get('tool_calls'))";
        private const string Gemma4V2CachedToolReasoningGate =
            "((preserve_thinking or message.get('" + Gemma4CachedToolReasoningMarker + "')) " +
            "and message.get('tool_calls'))";
        private const string Gemma4V2RawToolReplayBranch =
            "{%- if message.get('" + Gemma4RawToolCallReplayMarker + "') -%}" +
            "{{- message.get('" + Gemma4RawToolCallReplayMarker + "') -}}" +
            "{%- set ns.prev_message_type = 'tool_call' -%}" +
            "{%- elif message.get('tool_calls') -%}";

        private sealed class Gemma4ReplayTemplateVariants
        {
            public Gemma4ReplayTemplateVariants(string template)
            {
                bool shared =
                    template.Contains(Gemma4ToolResponseMacro, StringComparison.Ordinal)
                    && template.Contains(Gemma4ToolCallStateAssignment, StringComparison.Ordinal)
                    && template.Contains(Gemma4LoopMessagesIteration, StringComparison.Ordinal)
                    && template.Contains(Gemma4NonToolBranch, StringComparison.Ordinal)
                    && template.Contains(Gemma4ForwardToolCallBranch, StringComparison.Ordinal)
                    && template.Contains(Gemma4ForwardToolResultScan, StringComparison.Ordinal);

                if (shared
                    && OccursExactlyOnce(template, Gemma4ToolCallsBranch)
                    && template.Contains(Gemma4CurrentTurnReasoningCondition, StringComparison.Ordinal)
                    && template.Contains(Gemma4MessageStateNamespace, StringComparison.Ordinal))
                {
                    SupportsRawToolCallReplay = true;
                    CachedReasoning = template.Replace(
                        Gemma4CurrentTurnReasoningCondition,
                        Gemma4CachedToolReasoningCondition,
                        StringComparison.Ordinal);
                    RawToolCallReplay = CachedReasoning.Replace(
                        Gemma4ToolCallsBranch,
                        Gemma4RawToolReplayBranch,
                        StringComparison.Ordinal);
                }
                else if (shared
                    && OccursExactlyOnce(template, Gemma4V2ToolCallsBranch)
                    && OccursExactlyOnce(template, Gemma4V2CurrentTurnReasoningGate)
                    && template.Contains(Gemma4V2MessageStateNamespace, StringComparison.Ordinal))
                {
                    SupportsRawToolCallReplay = true;
                    CachedReasoning = template.Replace(
                        Gemma4V2CurrentTurnReasoningGate,
                        Gemma4V2CachedToolReasoningGate,
                        StringComparison.Ordinal);
                    RawToolCallReplay = CachedReasoning.Replace(
                        Gemma4V2ToolCallsBranch,
                        Gemma4V2RawToolReplayBranch,
                        StringComparison.Ordinal);
                }
                else
                {
                    SupportsRawToolCallReplay = false;
                    CachedReasoning = template;
                    RawToolCallReplay = template;
                }
            }

            private static bool OccursExactlyOnce(string template, string needle)
            {
                int first = template.IndexOf(needle, StringComparison.Ordinal);
                return first >= 0
                    && template.IndexOf(needle, first + needle.Length, StringComparison.Ordinal) < 0;
            }

            public bool SupportsRawToolCallReplay { get; }
            public string CachedReasoning { get; }
            public string RawToolCallReplay { get; }
        }

        // The GGUF template is immutable for a loaded model. Cache both recognition and
        // transformed variants by string identity so a long tool loop does not rescan and
        // reallocate the same multi-kilobyte Jinja source on every continuation.
        private static readonly ConditionalWeakTable<string, Gemma4ReplayTemplateVariants>
            Gemma4ReplayTemplates = new();

        /// <summary>
        /// True only for the canonical Gemma 4 template shape whose structured
        /// tool-call branch can be replaced losslessly. Requiring exactly one match
        /// keeps community templates on the existing adaptive fallback.
        /// </summary>
        internal static bool SupportsGemma4RawToolCallReplay(
            string template, string? architecture)
        {
            if (!string.Equals(architecture, "gemma4", StringComparison.Ordinal)
                || string.IsNullOrEmpty(template))
            {
                return false;
            }

            return Gemma4ReplayTemplates.GetValue(
                template,
                static value => new Gemma4ReplayTemplateVariants(value))
                .SupportsRawToolCallReplay;
        }

        private static string EnableGemma4CachedToolReasoningReplay(
            string template, List<ChatMessage> messages, string? architecture)
        {
            if (!string.Equals(architecture, "gemma4", StringComparison.Ordinal)
                || string.IsNullOrEmpty(template)
                || messages == null)
            {
                return template;
            }

            bool hasCachedToolRound = false;
            bool hasRawReplayPlaceholder = false;
            for (int i = 0; i < messages.Count; i++)
            {
                ChatMessage message = messages[i];
                if (message == null)
                    continue;
                if (message.Role == "assistant"
                    && message.ToolCalls is { Count: > 0 }
                    && message.RawOutputTokens is { Count: > 0 })
                {
                    hasCachedToolRound = true;
                }
                if (!string.IsNullOrEmpty(message.RawToolCallReplayPlaceholder))
                    hasRawReplayPlaceholder = true;
            }
            if (!hasCachedToolRound)
                return template;

            Gemma4ReplayTemplateVariants variants = Gemma4ReplayTemplates.GetValue(
                template,
                static value => new Gemma4ReplayTemplateVariants(value));
            if (!variants.SupportsRawToolCallReplay)
                return template;
            return hasRawReplayPlaceholder
                ? variants.RawToolCallReplay
                : variants.CachedReasoning;
        }

        /// <summary>
        /// Remove the sentinel and the framing newline the template emitted after it, so a
        /// re-rendered reasoning block is byte-identical to what the model generated.
        /// See the note in BuildJinja2Context.
        /// </summary>
        internal static string StripReasoningEndSentinel(string rendered)
        {
            if (string.IsNullOrEmpty(rendered)
                || !rendered.Contains(ReasoningEndSentinel, StringComparison.Ordinal))
            {
                return rendered;
            }

            // The newline the template adds between the reasoning and the channel close
            // goes with it. Ordered longest-first; the bare sentinel is the fallback for a
            // template that frames the block some other way, and dropping it alone is
            // still better than leaving a marker in the prompt.
            return rendered
                .Replace(ReasoningEndSentinel + "\r\n", string.Empty, StringComparison.Ordinal)
                .Replace(ReasoningEndSentinel + "\n", string.Empty, StringComparison.Ordinal)
                .Replace(ReasoningEndSentinel, string.Empty, StringComparison.Ordinal);
        }

        private static Dictionary<string, object> BuildJinja2Context(
            List<ChatMessage> messages, bool addGenerationPrompt,
            List<ToolFunction>? tools = null, bool enableThinking = false,
            string? architecture = null, string? reasoningEffort = null)
        {
            // Whether this family's template re-renders an assistant turn's reasoning,
            // and therefore whether handing it over is correct rather than a change in
            // what past turns look like. See ChatProtocol.RendersAssistantReasoning.
            bool passReasoning =
                ChatProtocolRegistry.For(architecture)?.RendersAssistantReasoning ?? false;
            bool passEveryTurnsReasoning =
                passReasoning && ChatProtocolRegistry.For(architecture)?.RendersReasoningOfEveryTurn == true;
            ChatProtocol? family = ChatProtocolRegistry.For(architecture);
            bool typedMessages = family?.TemplateEscapesControlTokens == true;

            BuildJinjaToolIds(messages, out string[][] callIds, out string?[] resultIds);
            var msgList = new List<object>();
            for (int messageIndex = 0; messageIndex < messages.Count; messageIndex++)
            {
                ChatMessage m = messages[messageIndex];
                var dict = new Dictionary<string, object>
                {
                    ["role"] = m.Role ?? "",
                    ["content"] = m.Content ?? ""
                };
                if (typedMessages && m.ImagePaths is { Count: > 0 })
                {
                    var parts = new List<object>();
                    IEnumerable<string> media = family!.TypedMediaParts?.Invoke(m)
                        ?? (m.IsVideo ? new[] { "video" } : m.ImagePaths.Select(_ => "image"));
                    foreach (string type in media)
                        parts.Add(new Dictionary<string, object> { ["type"] = type });
                    parts.Add(new Dictionary<string, object> { ["type"] = "text", ["text"] = m.Content ?? "" });
                    dict["content"] = parts;
                }
                // These templates retain explicitly supplied assistant reasoning in history.
                // Cached raw-token placeholders clear Thinking before this point,
                // so their already-framed reasoning is never rendered twice.
                if (typedMessages && m.Role == "assistant" && !string.IsNullOrEmpty(m.Thinking))
                    dict["reasoning_content"] = m.Thinking;
                if (resultIds[messageIndex] != null)
                    dict["tool_call_id"] = resultIds[messageIndex]!;
                if (passReasoning
                    && m.Role == "assistant"
                    && (m.ToolCalls is { Count: > 0 } || (passEveryTurnsReasoning && !string.IsNullOrEmpty(m.Thinking)))
                    && string.IsNullOrEmpty(m.RawToolCallReplayPlaceholder))
                {
                    // The reasoning, plus a sentinel marking where it ENDS.
                    //
                    // The template frames the channel itself, as
                    // '<|channel>thought(nl)' + text + '(nl)<channel|>'. The model does
                    // not: it writes '<|channel>thought(nl)' + text + '<channel|>', with
                    // whatever trailing newline the text itself happened to have. So the
                    // template's closing newline is one the cache does not contain when
                    // the reasoning ended without one, and one too many when it ended
                    // with one - and no value of `text` fixes both, which is why passing
                    // the reasoning alone still diverged by exactly one token.
                    //
                    // The sentinel is removed after rendering together with the newline
                    // the template put after it, leaving precisely the bytes the model
                    // produced. It also covers the empty case: a round that opened and
                    // closed the channel without thinking renders as the sentinel alone
                    // and collapses to the bare four-token channel, which no non-empty
                    // reasoning value could have produced.
                    string reasoning = (m.Thinking ?? string.Empty) + ReasoningEndSentinel;
                    dict["reasoning"] = reasoning;
                    dict["reasoning_content"] = reasoning;
                    if (m.RawOutputTokens is { Count: > 0 })
                        dict[Gemma4CachedToolReasoningMarker] = true;
                }
                if (m.ToolCalls != null && m.ToolCalls.Count > 0)
                {
                    var tcList = new List<object>();
                    for (int callIndex = 0; callIndex < m.ToolCalls.Count; callIndex++)
                    {
                        ToolCall tc = m.ToolCalls[callIndex];
                        tcList.Add(new Dictionary<string, object>
                        {
                            ["id"] = callIds[messageIndex][callIndex],
                            ["function"] = new Dictionary<string, object>
                            {
                                ["name"] = tc.Name,
                                ["arguments"] = NormalizeJinjaToolArgument(tc.Arguments) ?? new Dictionary<string, object?>()
                            }
                        });
                    }
                    dict["tool_calls"] = tcList;
                }
                if (!string.IsNullOrEmpty(m.RawToolCallReplayPlaceholder))
                    dict[Gemma4RawToolCallReplayMarker] = m.RawToolCallReplayPlaceholder;
                msgList.Add(dict);
            }

            string bosToken = "";

            var ctx = new Dictionary<string, object>
            {
                ["messages"] = msgList,
                ["add_generation_prompt"] = addGenerationPrompt,
                ["bos_token"] = bosToken,
                ["eos_token"] = "",
            };

            // Always defined, whichever way it is set. Templates written against
            // HF's apply_chat_template(enable_thinking=...) test the flag with
            // `enable_thinking is defined and enable_thinking is false` (Qwen 3.5
            // among them): leaving it out when false took the ELSE branch, which
            // is thinking ON, so a request with thinking off rendered exactly the
            // same prompt as one with it on and the model reasoned anyway. The
            // purpose-built Qwen 3.5 renderer had to be substituted for the off case
            // to work around that, and its prompt differed from the template's — so
            // toggling thinking between two turns of one chat diverged the prompt at
            // the tool block and re-prefilled the whole conversation.
            ctx["enable_thinking"] = enableThinking;
            if (typedMessages)
                ctx["disable_reasoning"] = !enableThinking;
            // Keep an omitted setting undefined so each published template can
            // apply its own default, rather than imposing Harmony's default.
            if (!string.IsNullOrWhiteSpace(reasoningEffort))
            {
                ctx["reasoning_effort"] = reasoningEffort.Trim().ToLowerInvariant();
                // Muse's published template names the same request setting
                // reasoning_strength; leaving it undefined silently selects high.
                if (ChatProtocolRegistry.For(architecture)?.Id == "muse-glimmer")
                    ctx["reasoning_strength"] = ctx["reasoning_effort"];
            }

            if (tools != null && tools.Count > 0)
            {
                var toolList = new List<object>();
                foreach (var t in tools)
                    toolList.Add(BuildToolDeclaration(t));
                ctx["tools"] = toolList;
            }

            return ctx;
        }

        // OpenAI history deserialization leaves JsonElement values inside the
        // argument dictionary. Templates use `value is string` to choose raw
        // XML text versus JSON: passing those elements through would quote an
        // ordinary string again and teach the next tool call the wrong format.
        // Build render-local containers so templates cannot mutate saved history.
        private static object? NormalizeJinjaToolArgument(object? value)
        {
            if (value is JsonElement json)
            {
                switch (json.ValueKind)
                {
                    case JsonValueKind.String: return json.GetString();
                    case JsonValueKind.True: return true;
                    case JsonValueKind.False: return false;
                    case JsonValueKind.Null:
                    case JsonValueKind.Undefined: return null;
                    case JsonValueKind.Object:
                        var properties = new Dictionary<string, object?>();
                        foreach (var property in json.EnumerateObject())
                            properties[property.Name] = NormalizeJinjaToolArgument(property.Value);
                        return properties;
                    case JsonValueKind.Array:
                        return json.EnumerateArray().Select(item => NormalizeJinjaToolArgument(item)).ToList();
                    case JsonValueKind.Number:
                        if (json.TryGetInt32(out int integer)) return integer;
                        if (json.TryGetInt64(out long wideInteger)) return wideInteger;
                        string raw = json.GetRawText();
                        if (BigInteger.TryParse(raw, NumberStyles.AllowLeadingSign,
                            CultureInfo.InvariantCulture, out var arbitraryInteger)) return arbitraryInteger;
                        if (json.TryGetDecimal(out decimal fraction) &&
                            JsonElement.DeepEquals(json, JsonSerializer.SerializeToElement(fraction))) return fraction;
                        // Keep out-of-range exponents/precision exact instead of
                        // rounding them through double or emitting Infinity.
                        return json.Clone();
                }
            }
            if (value is IDictionary<string, object?> dictionary)
                return dictionary.ToDictionary(pair => pair.Key, pair => NormalizeJinjaToolArgument(pair.Value));
            if (value is IList<object?> list)
                return list.Select(item => NormalizeJinjaToolArgument(item)).ToList();
            return value;
        }

        private static void BuildJinjaToolIds(
            List<ChatMessage> messages, out string[][] callIds, out string?[] resultIds)
        {
            callIds = new string[messages.Count][];
            resultIds = new string?[messages.Count];
            var usedIds = new HashSet<string>(StringComparer.Ordinal);
            foreach (ChatMessage message in messages)
            {
                if (!string.IsNullOrEmpty(message.ToolCallId)) usedIds.Add(message.ToolCallId);
                if (message.ToolCalls != null)
                    foreach (ToolCall call in message.ToolCalls)
                        if (!string.IsNullOrEmpty(call.Id)) usedIds.Add(call.Id);
            }

            int nextId = 0;
            string NewRenderId()
            {
                string id;
                do { id = "__tensorsharp_render_call_" + nextId++; }
                while (!usedIds.Add(id));
                return id;
            }

            for (int i = 0; i < messages.Count; i++)
            {
                ChatMessage message = messages[i];
                if (!string.IsNullOrEmpty(message.ToolCallId)) resultIds[i] = message.ToolCallId;
                if (message.ToolCalls is not { Count: > 0 }) continue;

                var ids = new string[message.ToolCalls.Count];
                for (int c = 0; c < ids.Length; c++)
                    ids[c] = string.IsNullOrEmpty(message.ToolCalls[c].Id)
                        ? NewRenderId() : message.ToolCalls[c].Id!;
                callIds[i] = ids;

                // Local tool loops without wire IDs return results in
                // call order. Give their render context an explicit association:
                // canonical Gemma compares IDs, and two missing IDs compare equal,
                // incorrectly naming every result after the last function.
                // Reserve explicit results first; they may arrive out of order.
                int end = i + 1;
                var explicitResults = new HashSet<string>(StringComparer.Ordinal);
                while (end < messages.Count && messages[end].Role == "tool")
                {
                    if (!string.IsNullOrEmpty(messages[end].ToolCallId))
                        explicitResults.Add(messages[end].ToolCallId!);
                    end++;
                }
                var unclaimed = new Queue<string>(ids.Where(id => !explicitResults.Contains(id)));
                for (int r = i + 1; r < end; r++)
                    if (string.IsNullOrEmpty(messages[r].ToolCallId))
                        resultIds[r] = unclaimed.Count > 0 ? unclaimed.Dequeue() : NewRenderId();
            }
        }

        /// <summary>
        /// Pre-process messages to inject multimodal placeholder tokens into the content string
        /// so the Jinja2 template's {{ message['content'] }} renders them correctly.
        /// </summary>
        // internal (not private) so the per-architecture marker mapping can be
        // unit-tested without a GGUF: a missing branch here means the image marker
        // never reaches the prompt, the vision encoder still runs, and its
        // embeddings are silently discarded.
        internal static List<ChatMessage> InjectMultimodalTokens(List<ChatMessage> messages, string? architecture)
        {
            var result = new List<ChatMessage>(messages.Count);
            foreach (var msg in messages)
            {
                bool hasMedia = (msg.ImagePaths != null && msg.ImagePaths.Count > 0) ||
                                (msg.AudioPaths != null && msg.AudioPaths.Count > 0) ||
                                (msg.VideoFilePaths != null && msg.VideoFilePaths.Count > 0);

                if (!hasMedia)
                {
                    result.Add(msg);
                    continue;
                }

                // Which placeholder tokens a family's template expects is declared
                // once, beside its renderer and its output parser, in
                // ChatProtocolRegistry. A text-only protocol declares none and the
                // message content is passed through unchanged.
                var sb = new StringBuilder();
                ChatProtocolRegistry.For(architecture)?.AppendMediaPlaceholders?.Invoke(msg, sb);

                sb.Append(msg.Content ?? "");

                result.Add(new ChatMessage
                {
                    Role = msg.Role,
                    Content = sb.ToString(),
                    ImagePaths = msg.ImagePaths,
                    ImageTimestamps = msg.ImageTimestamps,
                    AudioPaths = msg.AudioPaths,
                    TextFilePaths = msg.TextFilePaths,
                    TextFileNames = msg.TextFileNames,
                    HasFileBackedTextAttachments = msg.HasFileBackedTextAttachments,
                    AttachmentPaths = msg.AttachmentPaths,
                    AttachmentNames = msg.AttachmentNames,
                    IsVideo = msg.IsVideo,
                    VideoFilePaths = msg.VideoFilePaths,
                    ToolCalls = msg.ToolCalls,
                    ToolCallId = msg.ToolCallId,
                    Thinking = msg.Thinking,
                    RawOutputTokens = msg.RawOutputTokens,
                    RawPromptTrailingWhitespace = msg.RawPromptTrailingWhitespace,
                    SpeechFrames = msg.SpeechFrames,
                    RawToolCallReplayPlaceholder = msg.RawToolCallReplayPlaceholder,
                    CacheControl = msg.CacheControl,
                    ContentCacheBreakpoints = msg.ContentCacheBreakpoints,
                });
            }
            return result;
        }

        /// <summary>
        /// Render Mistral 3 chat template.
        /// Uses [SYSTEM_PROMPT]...[/SYSTEM_PROMPT] for system messages
        /// and [INST]...[/INST] for user messages.
        /// </summary>
        /// <summary>
        /// Hunyuan dense / Hy-MT2 chat framing, matching
        /// <c>tencent/Hy-MT2-1.8B</c> <c>chat_template.jinja</c>.
        /// Always opens with BOS; user turns do not carry the assistant marker —
        /// that is appended only when <paramref name="addGenerationPrompt"/> is set.
        /// llama.cpp's <c>LLM_CHAT_TEMPLATE_HUNYUAN_DENSE</c> (Hunyuan-4B-Instruct)
        /// omits BOS and glues the assistant marker onto the user turn; Hy-MT2
        /// does not.
        /// </summary>
        public static string RenderHunyuanDense(List<ChatMessage> messages, bool addGenerationPrompt = true)
        {
            var sb = new StringBuilder();
            int startIdx = 0;

            if (messages.Count > 0 && messages[0] != null && messages[0].Role == "system")
            {
                sb.Append("<｜hy_begin▁of▁sentence｜>");
                sb.Append(messages[0].Content);
                sb.Append("<｜hy_place▁holder▁no▁3｜>");
                startIdx = 1;
            }
            else
            {
                sb.Append("<｜hy_begin▁of▁sentence｜>");
            }

            for (int i = startIdx; i < messages.Count; i++)
            {
                ChatMessage msg = messages[i];
                if (msg == null)
                    continue;

                if (msg.Role == "user")
                {
                    sb.Append("<｜hy_User｜>");
                    sb.Append(msg.Content);
                }
                else if (msg.Role == "assistant")
                {
                    sb.Append("<｜hy_Assistant｜>");
                    sb.Append(msg.Content);
                    sb.Append("<｜hy_place▁holder▁no▁2｜>");
                }
            }

            if (addGenerationPrompt)
                sb.Append("<｜hy_Assistant｜>");
            else
                sb.Append("<｜hy_place▁holder▁no▁8｜>");

            return sb.ToString();
        }

        public static string RenderMistral3(List<ChatMessage> messages, bool addGenerationPrompt = true)
        {
            // Mistral 3 always takes this renderer (PreferOwnRenderer), which bypasses the
            // generic InjectMultimodalTokens pass the Jinja path runs, so the [IMG]
            // placeholders are added here. Without them the injector found no [IMG] to
            // expand, dropped the encoded image and the model answered from the text alone.
            messages = InjectMultimodalTokens(messages, "mistral3");
            var sb = new StringBuilder();
            int startIdx = 0;

            if (messages.Count > 0 && messages[0].Role == "system")
            {
                sb.Append("[SYSTEM_PROMPT]");
                sb.Append(messages[0].Content);
                sb.Append("[/SYSTEM_PROMPT]");
                startIdx = 1;
            }

            for (int i = startIdx; i < messages.Count; i++)
            {
                var msg = messages[i];
                if (msg.Role == "user")
                {
                    sb.Append("[INST]");
                    sb.Append(msg.Content);
                    sb.Append("[/INST]");
                }
                else if (msg.Role == "assistant")
                {
                    sb.Append(msg.Content);
                }
            }

            return sb.ToString();
        }

        /// <summary>
        /// Render GPT OSS / Harmony chat template.
        /// Matches the GGUF Jinja2 template: system message with model identity / date / channels,
        /// user/assistant messages with &lt;|start|&gt;role&lt;|message|&gt;content&lt;|end|&gt; framing,
        /// and a generation prompt of just &lt;|start|&gt;assistant (model generates channel tags).
        /// </summary>
        /// <param name="reasoningEffort">The <c>Reasoning:</c> level of the system message:
        /// <c>low</c>, <c>medium</c> (the default) or <c>high</c>. This line is the only
        /// lever over how long GPT-OSS reasons - the model always opens the
        /// <c>analysis</c> channel before its answer, so "thinking off" cannot be
        /// rendered and the caller maps it to <c>low</c> instead (see
        /// <see cref="ReasoningEffort.ForRequest"/>). It used to be hard-coded to
        /// <c>medium</c>, which is why a 256-token request with thinking off spent its
        /// whole budget in analysis and ended with no content.</param>
        public static string RenderHarmony(List<ChatMessage> messages, bool addGenerationPrompt = true,
            List<ToolFunction>? tools = null, bool enableThinking = false, string? reasoningEffort = null)
        {
            var sb = new StringBuilder();
            bool hasTools = tools != null && tools.Count > 0;
            string reasoningLevel = ReasoningEffort.Resolve(reasoningEffort);

            int startIdx = 0;
            string? developerContent = null;
            if (messages.Count > 0 && (messages[0].Role == "system" || messages[0].Role == "developer"))
            {
                developerContent = messages[0].Content;
                startIdx = 1;
            }

            // System message.
            sb.Append("<|start|>system<|message|>");
            sb.Append("You are ChatGPT, a large language model trained by OpenAI.\n");
            sb.Append("Knowledge cutoff: 2024-06\n");
            sb.Append($"Current date: {DateTime.Now:yyyy-MM-dd}\n\n");
            sb.Append("Reasoning: ").Append(reasoningLevel).Append("\n\n");
            sb.Append("# Valid channels: analysis, commentary, final. Channel must be included for every message.");
            if (hasTools)
                sb.Append("\nCalls to these tools must go to the commentary channel: 'functions'.");
            sb.Append("<|end|>");

            // Developer message carries the instructions and the tool namespace.
            if (!string.IsNullOrEmpty(developerContent) || hasTools)
            {
                sb.Append("<|start|>developer<|message|>");
                if (!string.IsNullOrEmpty(developerContent))
                {
                    sb.Append("# Instructions\n\n");
                    sb.Append(developerContent);
                    sb.Append("\n\n");
                }
                if (hasTools)
                {
                    sb.Append("# Tools\n\n");
                    RenderHarmonyToolNamespace(sb, "functions", tools!);
                }
                sb.Append("<|end|>");
            }

            // The name of the most recent assistant tool call; tool-result
            // messages are attributed to it (Harmony has no per-message tool id).
            string? lastToolName = null;
            for (int i = startIdx; i < messages.Count; i++)
            {
                var msg = messages[i];
                if (msg.Role == "assistant")
                {
                    if (msg.ToolCalls != null && msg.ToolCalls.Count > 0)
                    {
                        // Replay the reasoning that produced the call when available
                        // (Harmony keeps analysis for the active tool-call turn).
                        if (!string.IsNullOrEmpty(msg.Thinking))
                        {
                            sb.Append("<|start|>assistant<|channel|>analysis<|message|>");
                            sb.Append(msg.Thinking);
                            sb.Append("<|end|>");
                        }
                        foreach (var tc in msg.ToolCalls)
                        {
                            sb.Append("<|start|>assistant<|channel|>commentary to=functions.");
                            sb.Append(tc.Name);
                            sb.Append(" <|constrain|>json<|message|>");
                            sb.Append(SerializeToolArguments(tc.Arguments));
                            sb.Append("<|call|>");
                            lastToolName = tc.Name;
                        }
                        if (!string.IsNullOrEmpty(msg.Content))
                        {
                            sb.Append("<|start|>assistant<|channel|>final<|message|>");
                            sb.Append(msg.Content);
                            sb.Append("<|end|>");
                        }
                    }
                    else
                    {
                        sb.Append("<|start|>assistant<|channel|>final<|message|>");
                        sb.Append(msg.Content ?? "");
                        sb.Append("<|end|>");
                        lastToolName = null;
                    }
                }
                else if (msg.Role == "tool")
                {
                    sb.Append("<|start|>functions.");
                    sb.Append(lastToolName ?? "");
                    sb.Append(" to=assistant<|channel|>commentary<|message|>");
                    sb.Append(msg.Content ?? "");
                    sb.Append("<|end|>");
                }
                else
                {
                    sb.Append("<|start|>");
                    sb.Append(msg.Role);
                    sb.Append("<|message|>");
                    sb.Append(msg.Content ?? "");
                    sb.Append("<|end|>");
                }
            }
            if (addGenerationPrompt)
            {
                sb.Append("<|start|>assistant");
            }
            return sb.ToString();
        }

        /// <summary>
        /// Render the Harmony tool namespace, e.g.
        /// <code>## functions\n\nnamespace functions {\n\n// desc\ntype name = (_: {\nparam: string,\n}) => any;\n\n} // namespace functions</code>
        /// Matches the official gpt-oss chat template's TypeScript-style declarations.
        /// </summary>
        private static void RenderHarmonyToolNamespace(StringBuilder sb, string ns, List<ToolFunction> tools)
        {
            sb.Append("## ").Append(ns).Append("\n\n");
            sb.Append("namespace ").Append(ns).Append(" {\n\n");
            foreach (var tool in tools)
            {
                if (!string.IsNullOrEmpty(tool.Description))
                    sb.Append("// ").Append(tool.Description).Append('\n');
                sb.Append("type ").Append(tool.Name).Append(" = ");
                if (tool.Parameters != null && tool.Parameters.Count > 0)
                {
                    sb.Append("(_: {\n");
                    foreach (var kv in tool.Parameters)
                    {
                        var p = kv.Value;
                        if (!string.IsNullOrEmpty(p.Description))
                            sb.Append("// ").Append(p.Description).Append('\n');
                        sb.Append(kv.Key);
                        bool required = tool.Required != null && tool.Required.Contains(kv.Key);
                        if (!required)
                            sb.Append('?');
                        sb.Append(": ");
                        sb.Append(RenderHarmonyTsType(p));
                        sb.Append(",\n");
                    }
                    sb.Append("}) => any;\n\n");
                }
                else
                {
                    sb.Append("() => any;\n\n");
                }
            }
            sb.Append("} // namespace ").Append(ns);
        }

        /// <summary>Map a tool parameter to its Harmony TypeScript type.</summary>
        private static string RenderHarmonyTsType(ToolParameter p)
        {
            string type = (p.Type ?? "").ToLowerInvariant();
            switch (type)
            {
                case "string":
                    if (p.Enum != null && p.Enum.Count > 0)
                        return "\"" + string.Join("\" | \"", p.Enum) + "\"";
                    return "string";
                case "number":
                case "integer":
                    return "number";
                case "boolean":
                    return "boolean";
                case "array":
                    // ToolParameter does not carry item types; fall back to any[].
                    return "any[]";
                case "object":
                    return "object";
                default:
                    return "any";
            }
        }

        /// <summary>Serialize tool-call arguments to compact JSON for the Harmony commentary message.</summary>
        private static string SerializeToolArguments(Dictionary<string, object?>? arguments)
        {
            if (arguments == null || arguments.Count == 0)
                return "{}";
            return JsonSerializer.Serialize(arguments);
        }

        /// <summary>
        /// Render Gemma4 chat template.
        /// Uses &lt;|turn&gt;/&lt;turn|&gt; markers. Images use &lt;|image&gt;.
        /// When thinking is disabled the generation prompt includes an empty
        /// thinking block (&lt;|channel&gt;thought\n&lt;channel|&gt;) so the model
        /// skips thinking.
        ///
        /// BOS is NOT emitted here: the tokenizer prepends it (add_bos_token=true,
        /// encode addSpecial=true), exactly like the GGUF Jinja2 path (which renders
        /// an empty bos_token). Emitting a literal
        /// &lt;bos&gt; here too would double the BOS token in the prompt.
        /// </summary>
        public static string RenderGemma4(List<ChatMessage> messages, bool addGenerationPrompt = true,
            List<ToolFunction>? tools = null, bool enableThinking = false)
        {
            var sb = new StringBuilder();

            bool hasTools = tools != null && tools.Count > 0;
            bool hasSystem = messages.Count > 0 && (messages[0].Role == "system" || messages[0].Role == "developer");
            int startIdx = 0;

            if (hasSystem || hasTools || enableThinking)
            {
                sb.Append("<|turn>system\n");
                if (enableThinking)
                    sb.Append("<|think|>\n");
                if (hasSystem)
                {
                    sb.Append(messages[0].Content?.Trim() ?? "");
                    startIdx = 1;
                }
                if (hasTools)
                {
                    foreach (var tool in tools!)
                        sb.Append(RenderGemma4ToolDeclaration(tool));
                }
                sb.Append("<turn|>\n");
            }

            for (int i = startIdx; i < messages.Count; i++)
            {
                var msg = messages[i];
                string role = msg.Role == "assistant" ? "model" : (msg.Role ?? "");
                sb.Append($"<|turn>{role}\n");

                if (msg.Role == "assistant" && msg.ToolCalls != null)
                {
                    foreach (var tc in msg.ToolCalls)
                        sb.Append(FormatGemma4ToolCall(tc));
                    if (!string.IsNullOrEmpty(msg.Content))
                        sb.Append(StripGemma4Thinking(msg.Content));
                }
                else if (msg.Role == "assistant")
                {
                    sb.Append(StripGemma4Thinking(msg.Content ?? "").Trim());
                }
                else
                {
                    AppendGemma4MediaPlaceholders(msg, sb);
                    sb.Append(msg.Content?.Trim() ?? "");
                }
                sb.Append("<turn|>\n");
            }
            if (addGenerationPrompt)
            {
                sb.Append("<|turn>model\n");
            }
            return sb.ToString();
        }

        /// <summary>
        /// Gemma 4 has a tool's pictures and clips behind the result. Its templates write the result as one string,
        /// <c>response:NAME{value:&lt;|"|&gt;TEXT&lt;|"|&gt;}&lt;tool_response|&gt;</c>, and put the media there themselves only
        /// in later releases and for a list of content parts, so the placeholders are taken out of the string.
        /// </summary>
        internal static string PlaceGemma4ToolResultMedia(string rendered) => Regex.Replace(rendered,
            @"(response:[^{}\n]*\{value:<\|""\|>)((?:<\|(?:image|audio)>)+)(.*?<tool_response\|>)", "$1$3$2",
            RegexOptions.Singleline | RegexOptions.CultureInvariant);

        internal static void AppendGemma4MediaPlaceholders(ChatMessage message, StringBuilder text)
        {
            bool timed = message.ImagePaths != null && message.ImageTimestamps?.Count == message.ImagePaths.Count;
            // A history may carry video frames without source timestamps.
            // Preserve that framing without inventing frame times.
            if (message.IsVideo && message.ImagePaths != null && !timed) text.Append("<|video>");
            if (message.ImagePaths != null)
                for (int i = 0; i < message.ImagePaths.Count; ++i)
                {
                    if (timed && message.ImageTimestamps![i] is double time)
                    {
                        if (!double.IsFinite(time) || time < 0)
                            throw new ArgumentOutOfRangeException(nameof(message.ImageTimestamps));
                        // Gemma4Processor uses integer-truncated mm:ss source times.
                        if (i > 0) text.Append(' ');
                        text.Append(Math.Floor(time / 60).ToString("00", System.Globalization.CultureInfo.InvariantCulture))
                            .Append(':').Append(Math.Floor(time % 60).ToString("00", System.Globalization.CultureInfo.InvariantCulture))
                            .Append(' ');
                    }
                    text.Append("<|image>");
                }
            if (message.AudioPaths != null)
                foreach (var _ in message.AudioPaths) text.Append("<|audio>");
        }

        private static string RenderGemma4ToolDeclaration(ToolFunction tool)
        {
            const string q = "<|\"|>";
            var sb = new StringBuilder();
            sb.Append($"<|tool>declaration:{tool.Name}{{");
            sb.Append($"description:{q}{tool.Description ?? ""}{q}");

            bool hasParams = tool.Parameters != null && tool.Parameters.Count > 0;
            bool hasType = true;

            if (hasParams || hasType)
            {
                sb.Append(",parameters:{");
                bool needsComma = false;

                if (hasParams)
                {
                    sb.Append("properties:{");
                    var sortedKeys = new List<string>(tool.Parameters!.Keys);
                    sortedKeys.Sort(StringComparer.Ordinal);
                    bool first = true;
                    foreach (var key in sortedKeys)
                    {
                        var param = tool.Parameters[key];
                        if (!first) sb.Append(",");
                        first = false;
                        sb.Append($"{key}:{{");

                        bool hasContent = false;
                        if (!string.IsNullOrEmpty(param.Description))
                        {
                            sb.Append($"description:{q}{param.Description}{q}");
                            hasContent = true;
                        }
                        if (param.Enum != null && param.Enum.Count > 0 &&
                            (param.Type ?? "string").Equals("string", StringComparison.OrdinalIgnoreCase))
                        {
                            if (hasContent) sb.Append(",");
                            sb.Append("enum:[");
                            for (int i = 0; i < param.Enum.Count; i++)
                            {
                                if (i > 0) sb.Append(",");
                                sb.Append($"{q}{param.Enum[i]}{q}");
                            }
                            sb.Append("]");
                            hasContent = true;
                        }
                        if (hasContent) sb.Append(",");
                        sb.Append($"type:{q}{(param.Type ?? "string").ToUpper()}{q}}}");
                    }
                    sb.Append("}");
                    needsComma = true;
                }

                var requiredList = tool.Required;
                if (requiredList != null && requiredList.Count > 0)
                {
                    if (needsComma) sb.Append(",");
                    sb.Append("required:[");
                    for (int i = 0; i < requiredList.Count; i++)
                    {
                        if (i > 0) sb.Append(",");
                        sb.Append($"{q}{requiredList[i]}{q}");
                    }
                    sb.Append("]");
                    needsComma = true;
                }

                if (needsComma) sb.Append(",");
                sb.Append($"type:{q}OBJECT{q}}}");
            }
            sb.Append("}<tool|>");
            return sb.ToString();
        }

        private static string FormatGemma4ToolCall(ToolCall tc)
        {
            var sb = new StringBuilder();
            sb.Append($"<|tool_call>call:{tc.Name}{{");
            if (tc.Arguments != null)
            {
                var sortedKeys = new List<string>(tc.Arguments.Keys);
                sortedKeys.Sort(StringComparer.Ordinal);
                bool first = true;
                foreach (var key in sortedKeys)
                {
                    if (!first) sb.Append(",");
                    first = false;
                    sb.Append($"{key}:");
                    sb.Append(FormatGemma4ArgValue(tc.Arguments[key]));
                }
            }
            sb.Append("}<tool_call|>");
            return sb.ToString();
        }

        private static string FormatGemma4ArgValue(object? value)
        {
            const string q = "<|\"|>";
            if (value is string s)
                return $"{q}{s}{q}";
            if (value is bool b)
                return b ? "true" : "false";
            if (value is long l)
                return l.ToString();
            if (value is int i)
                return i.ToString();
            if (value is double d)
                return d == Math.Floor(d) ? ((long)d).ToString() : d.ToString(System.Globalization.CultureInfo.InvariantCulture);
            if (value is float f)
                return f == MathF.Floor(f) ? ((long)f).ToString() : f.ToString(System.Globalization.CultureInfo.InvariantCulture);
            if (value is Dictionary<string, object> dict)
            {
                var sb2 = new StringBuilder("{");
                var keys = new List<string>(dict.Keys);
                keys.Sort(StringComparer.Ordinal);
                bool first = true;
                foreach (var k in keys)
                {
                    if (!first) sb2.Append(",");
                    first = false;
                    sb2.Append($"{k}:{FormatGemma4ArgValue(dict[k])}");
                }
                sb2.Append("}");
                return sb2.ToString();
            }
            if (value is List<object> list)
            {
                var sb2 = new StringBuilder("[");
                for (int idx = 0; idx < list.Count; idx++)
                {
                    if (idx > 0) sb2.Append(",");
                    sb2.Append(FormatGemma4ArgValue(list[idx]));
                }
                sb2.Append("]");
                return sb2.ToString();
            }
            return value?.ToString() ?? "null";
        }

        /// <summary>
        /// Ensure a thinking-enabled Qwen 3.5/3.6 generation prompt ends with an OPEN
        /// thinking block "&lt;think&gt;\n" (note the trailing newline).
        ///
        /// The model's own Jinja chat template emits exactly "&lt;think&gt;\n" for the
        /// generation prompt when reasoning is enabled, but the blanket
        /// <c>Render(...).TrimEnd()</c> above strips that trailing newline, leaving a
        /// bare "&lt;think&gt;". This model (matching llama.cpp's behavior) treats a bare
        /// "&lt;think&gt;" as a signal to produce an EMPTY reasoning block: it immediately
        /// emits "\n\n&lt;/think&gt;" and skips chain-of-thought entirely, collapsing the
        /// answer to a short, lower-quality direct reply. Restoring the newline makes the
        /// model actually reason, producing token-for-token the same high-quality output
        /// as llama.cpp for the same prompt.
        /// </summary>
        private static string EnsureQwen35ThinkOpen(string result)
        {
            const string openThink = "<think>";
            if (result.EndsWith(openThink))
                result += "\n";
            return result;
        }

        /// <summary>
        /// Ensure a thinking-disabled Qwen 3.5/3.6 generation prompt ends with the
        /// CLOSED, empty block "&lt;think&gt;\n\n&lt;/think&gt;\n\n" the model's own template
        /// emits. The blanket <c>Render(...).TrimEnd()</c> strips the two trailing
        /// newlines; without them the cache holds a different token run from the one
        /// the purpose-built renderer (and the model's training data) end on.
        /// </summary>
        private static string EnsureQwen35ThinkClosed(string result)
        {
            const string closedThink = "<think>\n\n</think>";
            if (result.EndsWith(closedThink, StringComparison.Ordinal))
                result += "\n\n";
            return result;
        }

        private static string StripGemma4Thinking(string text)
        {
            var result = new StringBuilder();
            while (true)
            {
                int start = text.IndexOf("<|channel>", StringComparison.Ordinal);
                if (start < 0)
                {
                    result.Append(text);
                    break;
                }
                result.Append(text.Substring(0, start));
                int end = text.IndexOf("<channel|>", start, StringComparison.Ordinal);
                if (end < 0)
                    break;
                text = text.Substring(end + 10);
            }
            return result.ToString().Trim();
        }

        /// <summary>
        /// Expand image pad tokens in a token sequence.
        /// Replaces each single imagePadTokenId with tokenCounts[i] copies.
        /// </summary>
        public static List<int> ExpandImageTokens(List<int> tokens, int imagePadTokenId, int[] tokenCounts)
        {
            var result = new List<int>(tokens.Count + 1024);
            int imageIdx = 0;
            foreach (int token in tokens)
            {
                if (token == imagePadTokenId && imageIdx < tokenCounts.Length)
                {
                    int count = tokenCounts[imageIdx++];
                    for (int j = 0; j < count; j++)
                        result.Add(imagePadTokenId);
                }
                else
                {
                    result.Add(token);
                }
            }
            return result;
        }

    }
}
