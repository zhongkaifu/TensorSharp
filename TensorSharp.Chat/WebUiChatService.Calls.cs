// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
#nullable enable
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.Mcp;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Server.Realtime;
using TensorSharp.Server.RequestParsers;

namespace TensorSharp.Chat
{
    /// <summary>Calls: a live spoken conversation from the chat page, which hands work to the chat's agent (<see cref="VoiceCall"/>).</summary>
    public sealed partial class WebUiChatService
    {
        /// <summary>More skills than this are not named to the voice one by one.</summary>
        private const int MostSkillsNamed = 24;

        /// <summary><c>/api/models</c>' <c>calls</c>: <c>{ available, agent, reason }</c>: whether the loaded model can be called, whether it then has
        /// the chat's agent work for it, and why it cannot be called.</summary>
        internal object CallCapability()
        {
            string? reason = CallsUnavailableReason();
            return new { available = reason == null, agent = reason == null && AgentWorksOnCalls(), reason };
        }

        private string? CallsUnavailableReason()
            => !_svc.IsLoaded ? "No model loaded"
                : !_svc.IsAudioEncoderLoaded ? $"{_svc.LoadedModelName} does not hear."
                : WebUiSpeechRequest.UnavailableReason(_svc.SpeechOutputModel, _svc.Architecture);

        /// <summary>The model calls functions in a spoken conversation. (One that has a prompt for those and none for its use of tools does not.)</summary>
        private bool AgentWorksOnCalls()
            => SkillCapabilities.For(_svc.Architecture).ToolsRendered && _svc.SpeechOutputModel is { } speaker
                && (speaker.SpokenReplySystemPrompt(null) == null || speaker.AssistantSystemPrompt != null);

        /// <summary>
        /// <c>POST /api/voice/call</c> — how to hold a call in this chat. The body has the chat's choices as <c>/api/chat</c> takes them (<c>skills</c>,
        /// <c>mcp_servers</c>), the <c>voice</c>, <c>now</c>, what the user's clock shows (ISO 8601), <c>language</c>, the tag of the one the page is in,
        /// and the chat's <c>messages</c> so far (<c>role</c>, <c>content</c>, <c>call</c>).
        /// Answers <c>{ url, session, items, agent, sees }</c>: where the live conversation is, what its first <c>session.update</c> says, the items that it
        /// begins with, what goes between it and the agent (null: the model cannot have the agent work, and only talks), and whether the voice sees pictures.
        /// 409 <c>{ error }</c> where the model cannot be called.
        /// </summary>
        /// <param name="body">The request's.</param>
        /// <param name="url">The host's address of the live conversation.</param>
        public object DescribeCall(JsonElement body, string url = "/v1/realtime")
        {
            if (CallsUnavailableReason() is { } reason) throw new WebUiRequestRejectedException(409, new { error = reason });
            string? voice = Text(body, "voice");
            if (!DateTimeOffset.TryParse(Text(body, "now"), CultureInfo.InvariantCulture, DateTimeStyles.None, out DateTimeOffset now)) now = DateTimeOffset.Now;
            bool agent = AgentWorksOnCalls();
            var audio = new Dictionary<string, object>();
            if (_svc.Model is ISpeechTranscribingModel { WritesDownSpeech: true }) audio["input"] = new { transcription = new { } };
            // (The voice answers each time in the language it has just heard.)
            audio["output"] = string.IsNullOrWhiteSpace(voice) ? new { language = "auto" } : new { language = "auto", voice };
            var session = new Dictionary<string, object> { ["type"] = "realtime", ["audio"] = audio };
            if (agent)
            {
                session["instructions"] = CallInstructions(body, now);
                session["reasoning"] = new { instructions = VoiceCall.Situation(now, Text(body, "language")) };
                session["user_time"] = now;
                session["tools"] = VoiceCall.Functions;
            }
            string? said = VoiceCall.SoFar(MessagesOf(body), agent, (_svc.Model as ISpokenThoughtModel)?.SpokenThought?.Remembered);
            object[] items = said == null ? [] : [new { type = "message", role = "user", content = new[] { new { type = "input_text", text = said } } }];
            return new { url, session, items, agent = agent ? VoiceCall.Results : null, sees = _svc.Model.HasVisionEncoder() };
        }

        private static List<(string? Role, string? Text, string? Call)> MessagesOf(JsonElement body)
            => body.ValueKind == JsonValueKind.Object && body.TryGetProperty("messages", out JsonElement messages) && messages.ValueKind == JsonValueKind.Array
                ? messages.EnumerateArray().Select(message => (Text(message, "role"), Text(message, "content"), Text(message, "call"))).ToList() : [];

        private string CallInstructions(JsonElement body, DateTimeOffset now)
            => VoiceCall.Instructions(ChatGenerationPipeline.LiveSystemPrompt(_svc.SpeechOutputModel, null), AgentAbilities(body), now, Text(body, "language"),
                (_svc.Model as ISpokenThoughtModel)?.SpokenThought?.ThinkRule);

        /// <summary>Have the model read what the calls of this host begin with before anybody calls: the first answer of the first ones would wait for it.
        /// False: there is nothing to read.</summary>
        public async Task<bool> PrepareCallsAsync(CancellationToken cancellationToken)
        {
            if (CallsUnavailableReason() != null || !AgentWorksOnCalls()) return false;
            await using var model = new HostedRealtimeModel(_svc, _options, _loggerFactory.CreateLogger<HostedRealtimeModel>());
            if (!model.ReadsAhead) return false;
            List<ToolFunction> functions = ToolFunctionParser.ParseOpenAIResponses(JsonSerializer.SerializeToElement(new { tools = VoiceCall.Functions }));
            RealtimeReplyRequest CallAt(DateTimeOffset time) => new()
            {
                History = new List<ChatMessage> { new() { Role = "system", Content = CallInstructions(default, time) } }, ReasoningInstructions = VoiceCall.Situation(time),
                Tools = functions, Speaks = true,
            };
            DateTimeOffset now = DateTimeOffset.Now;
            await model.ReadAheadAsync(CallAt(now), CallAt(now.AddDays(1)), cancellationToken).ConfigureAwait(false);
            return true;
        }

        /// <summary>How long <see cref="AddToTurnAsync"/> lets a caller that can ask again wait: a browser gives up a request after a minute without an answer.</summary>
        internal TimeSpan LongestAdditionWait { get; init; } = TimeSpan.FromSeconds(20);

        /// <summary>Of a chat's request (true): it is the one before it, begun anew by the host after a fault.</summary>
        public const string SameTurn = "sameTurn";

        /// <summary>
        /// <c>POST /api/chat/add</c> <c>{ sessionId, text, id }</c> — say more to the turn that is running in a chat, without starting it anew: its agent
        /// reads it between two steps of its work. Answers <c>{ read }</c> once it has, or once the turn is over without (false; also where none runs).
        /// With an <c>id</c> of the caller's, <c>read</c> is null where neither is so within 20 seconds, and the same request can be sent again, also
        /// after a connection that was lost: it is the same addition, which the agent reads once.
        /// </summary>
        public async Task<object> AddToTurnAsync(JsonElement body, CancellationToken cancellationToken)
        {
            if (Text(body, "text") is not { } text || string.IsNullOrWhiteSpace(text)) throw new WebUiRequestRejectedException(400, new { error = "'text' is required." });
            ChatSession? session = Text(body, "sessionId") is { Length: > 0 } id ? _sessions.GetSession(id) : null;
            if (session == null || session.IsDisposed) throw new WebUiRequestRejectedException(404, new { error = "'sessionId' names no chat." });
            if (session.SharedAcrossConversations) return new { read = (bool?)false };
            string? known = Text(body, "id");
            Task<bool> read = session.WebUiTurns.AddAsync(text, known);
            try
            {
                return new { read = (bool?)await read.WaitAsync(known == null ? Timeout.InfiniteTimeSpan : LongestAdditionWait, cancellationToken).ConfigureAwait(false) };
            }
            catch (TimeoutException)
            {
                return new { read = (bool?)null };
            }
        }

        private static string? Text(JsonElement body, string name)
            => body.ValueKind == JsonValueKind.Object && body.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;

        /// <summary>What an agent's turn in this chat can do, for the voice that is to know what to ask it for.</summary>
        internal IReadOnlyList<string> AgentAbilities(JsonElement body)
        {
            var abilities = new List<string> { "think longer about a hard question, and write long texts, tables and code into the chat" };
            if (_codeRunner is { CanRun: true })
                abilities.Add("run commands and programs on this computer, and read, write and change files in the chat's folder"
                    + (_options.SkillsAllowNetwork ? "" : ", without the internet"));
            if (_options.Mcp is { } mcp)
            {
                List<string>? chosen = SkillSelectionParser.ParseMcpServers(body);
                foreach (McpServerStatus server in mcp.Servers.Where(server => server is { Connected: true, Tools: > 0 }
                    && (chosen == null || chosen.Contains(server.Name, StringComparer.OrdinalIgnoreCase))))
                {
                    McpCatalogEntry? entry = _options.McpRegistry?.Find(server.Name) ?? McpCatalog.Find(server.Name);
                    abilities.Add(entry is { Description.Length: > 0 } ? $"use {entry.Name}: {entry.Description}" : $"use {server.Name}");
                }
            }
            if (_options.SkillsEnabled)
            {
                List<string> skills = SkillSelectionParser.Parse(body) ?? _options.DefaultSkills.ToList();
                bool all = SkillSelectionParser.ParseDiscovery(body) ?? _options.SkillsDiscovery;
                if (all && SkillSelectionParser.Parse(body) is not { Count: 0 })
                    skills = skills.Union(_skills.Skills.Select(skill => skill.Name), StringComparer.OrdinalIgnoreCase).ToList();
                if (skills.Count > 0)
                    abilities.Add($"follow its skills for special work: {string.Join(", ", skills.Take(MostSkillsNamed))}{(skills.Count > MostSkillsNamed ? " and others" : "")}");
            }
            return abilities;
        }
    }
}
