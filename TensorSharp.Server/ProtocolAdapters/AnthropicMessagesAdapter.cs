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
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.RequestParsers;
using TensorSharp.Server.ResponseSerializers;
using TensorSharp.Server.Skills;
using TensorSharp.Server.StreamingWriters;

namespace TensorSharp.Server.ProtocolAdapters;

/// <summary>
/// Implements Anthropic's Messages API (<c>POST /v1/messages</c>,
/// <c>POST /v1/messages/count_tokens</c>, and the Anthropic shape of <c>GET /v1/models</c>),
/// so the Anthropic SDKs and the clients built on them (Claude Code with
/// <c>ANTHROPIC_BASE_URL</c>, ...) can talk to the hosted model.
///
/// <para>
/// The request is translated into the shared chat shape (<see cref="ChatMessageParser.ParseAnthropic"/>,
/// <see cref="ToolFunctionParser.ParseAnthropic"/>) and runs through the same pipeline as the OpenAI
/// routes: the model's chat template and output parser, prompt caching, Agent Skills and LoRA. The
/// reply comes back as a <c>message</c> of <c>thinking</c>, <c>text</c> and <c>tool_use</c> blocks, or
/// as Anthropic's typed event stream (<c>message_start</c>, <c>content_block_*</c>,
/// <c>message_delta</c>, <c>message_stop</c>, <c>ping</c>).
/// </para>
/// <para>
/// Like the other routes it serves the one hosted model: <c>model</c> must name it (its file name or
/// id). What a local model cannot do is refused or reported rather than faked: Anthropic's own server
/// tools are skipped, url/file images are not fetched, and an assistant prefill (a final assistant
/// message) is a 400.
/// </para>
/// </summary>
public sealed class AnthropicMessagesAdapter
{
    private const string Route = "/v1/messages";

    private readonly ModelService _svc;
    private readonly ServerHostingOptions _options;
    private readonly UploadStoragePolicy _uploads;
    private readonly SkillRegistry _skills;
    private readonly ICodeRunner? _codeRunner;
    private readonly SessionWorkspaceManager _workspaces;
    private readonly ILoggerFactory _loggerFactory;

    /// <summary>How long a stream may go without a byte before it is sent a <c>ping</c> event.
    /// Settable for tests.</summary>
    internal TimeSpan KeepAliveInterval { get; init; } = StreamKeepAlive.DefaultInterval;

    public AnthropicMessagesAdapter(
        ModelService svc,
        ServerHostingOptions options,
        UploadStoragePolicy uploads,
        SkillRegistry skills,
        ICodeRunner? codeRunner,
        SessionWorkspaceManager workspaces,
        ILoggerFactory loggerFactory)
    {
        _svc = svc ?? throw new ArgumentNullException(nameof(svc));
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _uploads = uploads ?? throw new ArgumentNullException(nameof(uploads));
        _skills = skills ?? throw new ArgumentNullException(nameof(skills));
        _codeRunner = codeRunner;
        _workspaces = workspaces;
        _loggerFactory = loggerFactory ?? throw new ArgumentNullException(nameof(loggerFactory));
    }

    /// <summary>True when a request comes from an Anthropic client: every Anthropic SDK sends
    /// <c>anthropic-version</c>. Routes both APIs share (<c>GET /v1/models</c>) answer in its shape then.</summary>
    public static bool IsAnthropicRequest(HttpRequest request)
        => request.Headers.ContainsKey("anthropic-version");

    // ---- Request -------------------------------------------------------------

    /// <summary>A request the API refuses: the status and the message of its error envelope.</summary>
    private sealed class RequestRejected(int status, string message) : Exception(message)
    {
        public int Status { get; } = status;
    }

    private sealed class MessagesRequest
    {
        /// <summary>The model the client named (it must be the hosted one); the reply echoes it, as the API does.</summary>
        public required string Model { get; init; }
        public bool Stream { get; init; }
        public int MaxTokens { get; init; }
        public required SamplingConfig Sampling { get; init; }
        public bool Think { get; init; }
        public int? ThinkingBudget { get; init; }
        public required List<ChatMessage> Messages { get; init; }
        /// <summary>The client's tools as they are offered (null with tool_choice none, or none declared).</summary>
        public List<ToolFunction>? Tools { get; init; }
        public bool ToolsDisabled { get; init; }
        public bool DisableParallelToolUse { get; init; }
        /// <summary>tools, tool_choice and parallel_tool_calls in OpenAI's spelling, for the
        /// tool-choice checks and grammars the OpenAI route compiles from them.</summary>
        public JsonElement OpenAIToolShim { get; init; }
    }

    /// <summary>
    /// Read and check a Messages (or count_tokens) request. Every refusal is a
    /// <see cref="RequestRejected"/>, an <see cref="UploadLimitExceededException"/> or a
    /// <see cref="JsonException"/> (a malformed block).
    /// </summary>
    private MessagesRequest ParseRequest(JsonElement body, ILogger logger, bool counting)
    {
        if (body.ValueKind != JsonValueKind.Object)
            throw new RequestRejected(400, "The request body must be a JSON object.");
        if (!body.TryGetProperty("model", out JsonElement modelEl) || modelEl.ValueKind != JsonValueKind.String
            || string.IsNullOrWhiteSpace(modelEl.GetString()))
            throw new RequestRejected(400, "model: Field required.");
        if (!body.TryGetProperty("messages", out JsonElement messagesEl) || messagesEl.ValueKind != JsonValueKind.Array)
            throw new RequestRejected(400, "messages: Field required.");

        int? requestedMaxTokens = null;
        if (!counting && body.TryGetProperty("max_tokens", out JsonElement maxEl) && maxEl.ValueKind != JsonValueKind.Null)
        {
            if (maxEl.ValueKind != JsonValueKind.Number || !maxEl.TryGetInt32(out int parsedMax))
                throw new RequestRejected(400, "max_tokens: Input should be a valid integer.");
            if (parsedMax < 1)
                throw new RequestRejected(400, "max_tokens: Input should be greater than or equal to 1.");
            requestedMaxTokens = parsedMax;
        }

        bool stream = !counting && body.TryGetProperty("stream", out JsonElement streamEl) && streamEl.ValueKind == JsonValueKind.True;

        if (body.TryGetProperty("stop_sequences", out JsonElement stopEl) && stopEl.ValueKind != JsonValueKind.Null
            && (stopEl.ValueKind != JsonValueKind.Array || stopEl.EnumerateArray().Any(s => s.ValueKind != JsonValueKind.String)))
            throw new RequestRejected(400, "stop_sequences: Input should be a list of strings.");
        if (!SamplingConfigParser.TryValidateIgnoreEos(body, out string ignoreEosError))
            throw new RequestRejected(400, ignoreEosError);
        SamplingConfig sampling = SamplingConfigParser.ParseAnthropic(body, _options.SamplingDefaultsFor(_svc.Model));

        (bool think, int? budget) = ParseThinking(body);

        List<ToolFunction>? tools = ToolFunctionParser.ParseAnthropic(body, out List<string> skippedTools);
        if (skippedTools.Count > 0)
            logger.LogWarning(LogEventIds.RequestContentDropped,
                "{Route}: skipped Anthropic-defined tool(s) {Tools}: only custom tools (name, description, input_schema) " +
                "can be offered to a local model.", Route, string.Join(", ", skippedTools));
        if (tools != null)
            foreach (ToolFunction tool in tools)
                if (string.IsNullOrWhiteSpace(tool.Name))
                    throw new RequestRejected(400, "tools: every tool needs a name.");

        (string? choice, string? named, bool disableParallel) = ParseToolChoice(body, tools);
        bool toolsDisabled = choice == "none";
        if (_svc.IsDiffusionModel && ((tools is { Count: > 0 } && !toolsDisabled) || choice is "any" or "tool"))
            throw new RequestRejected(400, "The loaded model generates by block diffusion and has no tool-call channel; " +
                "remove tools and tool_choice from the request (only tool_choice {\"type\": \"none\"} is accepted).");

        JsonElement systemEl = body.TryGetProperty("system", out JsonElement s) ? s : default;
        List<ChatMessage> messages = ChatMessageParser.ParseAnthropic(messagesEl, systemEl, _uploads, logger);

        // An assistant prefill: Anthropic continues the final assistant message. The chat
        // templates this server renders close every assistant turn they are given, so the model
        // would start a new reply instead; that is refused rather than answered differently. An
        // empty final assistant message prefills nothing and is dropped.
        if (messages.Count > 0 && messages[^1].Role == "assistant")
        {
            ChatMessage last = messages[^1];
            if (!string.IsNullOrWhiteSpace(last.Content) || last.ToolCalls is { Count: > 0 } || last.ImagePaths is { Count: > 0 })
                throw new RequestRejected(400, "Prefilling the assistant turn (a final assistant message) is not supported " +
                    "by this server: end the messages with a user turn.");
            messages.RemoveAt(messages.Count - 1);
        }
        if (!messages.Any(m => m.Role != "system"))
            throw new RequestRejected(400, "messages: at least one message is required.");

        return new MessagesRequest
        {
            Model = modelEl.GetString()!,
            Stream = stream,
            MaxTokens = _options.ResolveMaxTokens(requestedMaxTokens),
            Sampling = sampling,
            Think = think,
            ThinkingBudget = budget,
            Messages = messages,
            Tools = toolsDisabled ? null : tools,
            ToolsDisabled = toolsDisabled,
            DisableParallelToolUse = disableParallel,
            OpenAIToolShim = OpenAIToolShim(tools, choice, named, disableParallel),
        };
    }

    /// <summary><c>thinking</c>: <c>{"type": "enabled", "budget_tokens": n}</c>, <c>{"type": "adaptive"}</c>
    /// or <c>{"type": "disabled"}</c> (the default). The budget caps the reasoning of a family the
    /// pipeline can budget (it ends the turn, or closes the reasoning, when it is spent).</summary>
    private static (bool Think, int? Budget) ParseThinking(JsonElement body)
    {
        if (!body.TryGetProperty("thinking", out JsonElement thinking) || thinking.ValueKind == JsonValueKind.Null)
            return (false, null);
        if (thinking.ValueKind != JsonValueKind.Object || !thinking.TryGetProperty("type", out JsonElement type)
            || type.ValueKind != JsonValueKind.String)
            throw new RequestRejected(400, "thinking.type: Field required.");
        switch (type.GetString())
        {
            case "disabled":
                return (false, null);
            case "adaptive":
                return (true, null);
            case "enabled":
                if (!thinking.TryGetProperty("budget_tokens", out JsonElement budgetEl) || budgetEl.ValueKind == JsonValueKind.Null)
                    return (true, null);
                if (budgetEl.ValueKind != JsonValueKind.Number || !budgetEl.TryGetInt32(out int budget) || budget < 1)
                    throw new RequestRejected(400, "thinking.budget_tokens: Input should be a positive integer.");
                return (true, budget);
            default:
                throw new RequestRejected(400, "thinking.type: Input should be 'enabled', 'adaptive' or 'disabled'.");
        }
    }

    /// <summary><c>tool_choice</c>: <c>{"type": "auto" | "any" | "tool" | "none", "name"?,
    /// "disable_parallel_tool_use"?}</c>. Null when absent.</summary>
    private static (string? Choice, string? Named, bool DisableParallel) ParseToolChoice(JsonElement body, List<ToolFunction>? tools)
    {
        if (!body.TryGetProperty("tool_choice", out JsonElement choiceEl) || choiceEl.ValueKind == JsonValueKind.Null)
            return (null, null, false);
        if (choiceEl.ValueKind != JsonValueKind.Object || !choiceEl.TryGetProperty("type", out JsonElement typeEl)
            || typeEl.ValueKind != JsonValueKind.String)
            throw new RequestRejected(400, "tool_choice.type: Field required.");
        string choice = typeEl.GetString()!;
        if (choice is not ("auto" or "any" or "tool" or "none"))
            throw new RequestRejected(400, "tool_choice.type: Input should be 'auto', 'any', 'tool' or 'none'.");
        bool disableParallel = choiceEl.TryGetProperty("disable_parallel_tool_use", out JsonElement dp) && dp.ValueKind == JsonValueKind.True;
        string? named = null;
        if (choice == "tool")
        {
            if (!choiceEl.TryGetProperty("name", out JsonElement nameEl) || nameEl.ValueKind != JsonValueKind.String
                || string.IsNullOrEmpty(nameEl.GetString()))
                throw new RequestRejected(400, "tool_choice.name: Field required.");
            named = nameEl.GetString();
            if (tools == null || !tools.Any(t => string.Equals(t.Name, named, StringComparison.Ordinal)))
                throw new RequestRejected(400, $"tool_choice.name: Tool '{named}' not found in tools.");
        }
        if (choice is "any" or "tool" && tools is not { Count: > 0 })
            throw new RequestRejected(400, "tool_choice: requires at least one tool in tools.");
        return (choice, named, disableParallel);
    }

    /// <summary>The client's tools and its choice in the Chat Completions spelling, for
    /// <see cref="OpenAIChatAdapter.ValidateClientToolChoice"/> and the families whose
    /// required or named choice is enforced by a grammar.</summary>
    private static JsonElement OpenAIToolShim(List<ToolFunction>? tools, string? choice, string? named, bool disableParallel)
    {
        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream))
        {
            writer.WriteStartObject();
            if (tools is { Count: > 0 })
            {
                writer.WriteStartArray("tools");
                foreach (ToolFunction tool in tools)
                {
                    writer.WriteStartObject();
                    writer.WriteString("type", "function");
                    writer.WriteStartObject("function");
                    writer.WriteString("name", tool.Name);
                    writer.WriteString("description", tool.Description);
                    writer.WritePropertyName("parameters");
                    if (!string.IsNullOrEmpty(tool.ParametersSchemaJson))
                        writer.WriteRawValue(tool.ParametersSchemaJson);
                    else
                        writer.WriteRawValue("{\"type\":\"object\",\"properties\":{}}");
                    writer.WriteEndObject();
                    writer.WriteEndObject();
                }
                writer.WriteEndArray();
            }
            switch (choice)
            {
                case "auto": writer.WriteString("tool_choice", "auto"); break;
                case "none": writer.WriteString("tool_choice", "none"); break;
                case "any": writer.WriteString("tool_choice", "required"); break;
                case "tool":
                    writer.WriteStartObject("tool_choice");
                    writer.WriteString("type", "function");
                    writer.WriteStartObject("function");
                    writer.WriteString("name", named);
                    writer.WriteEndObject();
                    writer.WriteEndObject();
                    break;
            }
            if (disableParallel)
                writer.WriteBoolean("parallel_tool_calls", false);
            writer.WriteEndObject();
        }
        using JsonDocument doc = JsonDocument.Parse(stream.ToArray());
        return doc.RootElement.Clone();
    }

    private static async Task<JsonElement?> ReadBodyAsync(HttpContext ctx)
    {
        try
        {
            return await JsonSerializer.DeserializeAsync<JsonElement>(ctx.Request.Body, cancellationToken: ctx.RequestAborted)
                .ConfigureAwait(false);
        }
        catch (JsonException ex)
        {
            await WriteErrorAsync(ctx, 400, $"Could not read the request body: {ex.Message}").ConfigureAwait(false);
            return null;
        }
    }

    // ---- POST /v1/messages ---------------------------------------------------

    public async Task MessagesAsync(HttpContext ctx)
    {
        ILogger logger = _loggerFactory.CreateLogger("TensorSharp.Server.Anthropic.Messages");
        if (await ReadBodyAsync(ctx).ConfigureAwait(false) is not { } body)
            return;

        MessagesRequest request;
        try
        {
            request = ParseRequest(body, logger, counting: false);
        }
        catch (RequestRejected ex)
        {
            logger.LogWarning(LogEventIds.HttpRequestRejected, "{Route} rejected: {Error}", Route, ex.Message);
            await WriteErrorAsync(ctx, ex.Status, ex.Message).ConfigureAwait(false);
            return;
        }
        catch (UploadLimitExceededException ex)
        {
            logger.LogWarning(LogEventIds.UploadRejected, "{Route} attachment rejected: {Reason}", Route, ex.Message);
            await WriteErrorAsync(ctx, ex.StatusCode, ex.Message).ConfigureAwait(false);
            return;
        }
        catch (JsonException ex)
        {
            logger.LogWarning(LogEventIds.HttpRequestRejected, "{Route} rejected: {Error}", Route, ex.Message);
            await WriteErrorAsync(ctx, 400, ex.Message).ConfigureAwait(false);
            return;
        }

        string requestId = AnthropicResponseFactory.NewMessageId();
        ServerSpan.SetResponseId(ctx, requestId);

        // Agent Skills (a TensorSharp extension, as on the OpenAI routes): a request gets none of this
        // host's tools (skills, the shell, sub-agents, MCP servers) unless it asks for them, with or
        // without tools of its own (SkillRequestPlan.Create's hostToolsOnRequestOnly).
        IReadOnlyList<string>? requestedSkills = SkillSelectionParser.Parse(body);
        if (requestedSkills is { Count: > 0 } && !_options.SkillsEnabled)
        {
            await WriteErrorAsync(ctx, 400, "Agent skills are disabled on this server (--no-skills).").ConfigureAwait(false);
            return;
        }
        bool? requestedDiscovery = SkillSelectionParser.ParseDiscovery(body);
        using RequestWorkspaceLease? workspaceLease = RequestWorkspaceLease.Acquire(
            _workspaces, _codeRunner, _svc.Architecture, allowTools: !request.ToolsDisabled
                && SkillRequestPlan.ClientRequestsSkills(requestedSkills, requestedDiscovery));
        SkillRequestPlan? skillPlan = SkillRequestPlan.Create(
            _skills, requestedSkills, requestedDiscovery, request.Tools,
            _svc.Architecture, _svc.ContextTokens, _options, out IReadOnlyList<string> unknownSkills,
            allowTools: !request.ToolsDisabled, codeRunner: _codeRunner,
            workspace: workspaceLease?.Workspace, logger: logger,
            multiAgent: SkillSelectionParser.ParseMultiAgent(body),
            mcpServers: SkillSelectionParser.ParseMcpServers(body),
            hostToolsOnRequestOnly: true);
        if (unknownSkills.Count > 0)
        {
            await WriteErrorAsync(ctx, 400,
                $"No skill called '{unknownSkills[0]}' is installed. GET /v1/skills lists what this server has.").ConfigureAwait(false);
            return;
        }
        if (skillPlan != null)
        {
            skillPlan.ClientStreamsAppendOnly = request.Stream;
            skillPlan.ClientReadsWholeReply = !request.Stream;
        }
        List<ToolFunction>? effectiveTools = skillPlan?.Tools ?? request.Tools;

        // Required and named tool choices, checked (and on the families that compile one, enforced
        // by a grammar) exactly as the OpenAI route does.
        TensorSharp.Runtime.Grammar.IToolCallGrammar? toolGrammar = null;
        try
        {
            JsonElement shim = request.OpenAIToolShim;
            OpenAIChatAdapter.ValidateClientToolChoice(shim, request.Tools);
            if (ChatProtocolRegistry.For(_svc.Architecture)?.Id == "deepseek41")
                toolGrammar = OpenAIChatAdapter.PrepareDeepSeek41ToolGrammar(shim, request.Tools, effectiveTools, null);
            else if (ChatProtocolRegistry.For(_svc.Architecture)?.Id == "minimax-m3")
                toolGrammar = OpenAIChatAdapter.PrepareMiniMaxM3ToolGrammar(shim, request.Tools, null);
            else if (OpenAIChatAdapter.UsesQwenXmlToolGrammar(_svc.Architecture, _svc.ChatTemplate))
                toolGrammar = OpenAIChatAdapter.PrepareQwenXmlToolGrammar(shim, request.Tools, null);
        }
        catch (Exception ex) when (ex is NotSupportedException or JsonException or ArgumentException)
        {
            await WriteErrorAsync(ctx, 400, ex.Message).ConfigureAwait(false);
            return;
        }

        List<ChatMessage> inferenceMessages = request.Messages;
        if (skillPlan != null)
        {
            inferenceMessages = skillPlan.Apply(inferenceMessages);
            if (logger.IsEnabled(LogLevel.Information))
                logger.LogInformation(LogEventIds.SkillSelected,
                    "{Route} skills: id={MessageId} selected={Selected} tools={ToolsOffered}",
                    Route, requestId, skillPlan.DescribeSelection(), skillPlan.ToolsOffered);
        }

        // LoRA (a TensorSharp extension): a loaded adapter named by `lora`, resolved before any output.
        TextLoraAdapter? lora = null;
        if (body.TryGetProperty("lora", out JsonElement loraProp) && loraProp.ValueKind != JsonValueKind.Null)
        {
            if (loraProp.ValueKind != JsonValueKind.String)
            {
                await WriteErrorAsync(ctx, 400, "lora must be a string naming a loaded adapter, or \"none\"").ConfigureAwait(false);
                return;
            }
            if (!_svc.TryResolveLoraRequest(loraProp.GetString(), out lora, out LoraRequestError? loraError))
            {
                await WriteErrorAsync(ctx, 400, loraError!.Message).ConfigureAwait(false);
                return;
            }
        }

        if (logger.IsEnabled(LogLevel.Information))
        {
            string lastUser = LoggingExtensions.SanitizeForLog(
                request.Messages.LastOrDefault(m => m.Role == "user")?.Content ?? string.Empty, 512);
            logger.LogInformation(LogEventIds.ChatStarted,
                "{Route} request: id={MessageId} model={Model} stream={Stream} maxTokens={MaxTokens} messages={Messages} tools={Tools} thinking={Thinking} thinkingBudget={ThinkingBudget} userInput=\"{LastUser}\"",
                Route, requestId, request.Model, request.Stream, request.MaxTokens, request.Messages.Count,
                request.Tools?.Count ?? 0, request.Think, request.ThinkingBudget, LogContent.Of(lastUser));
        }

        if (!HostedModelGuard.TryEnsureHostedModelLoaded(_svc, request.Model,
                _options.StartupModelPath, _options.StartupMmProjPath, _options.DefaultBackend, out string loadError))
        {
            await WriteErrorAsync(ctx, 404, loadError).ConfigureAwait(false);
            return;
        }
        SamplingConfig sampling = WithToolCallGrammar(request.Sampling, toolGrammar, request.Think);

        if (request.Stream)
            await StreamAsync(ctx, requestId, request, inferenceMessages, effectiveTools, sampling, skillPlan, lora, logger)
                .ConfigureAwait(false);
        else
            await CompleteAsync(ctx, requestId, request, inferenceMessages, effectiveTools, sampling, skillPlan, lora, logger)
                .ConfigureAwait(false);
    }

    private SamplingConfig WithToolCallGrammar(SamplingConfig config, TensorSharp.Runtime.Grammar.IToolCallGrammar? plan, bool thinking)
    {
        if (plan == null)
            return config;
        var tokenizer = _svc.Model?.Tokenizer
            ?? throw new InvalidOperationException("The tool-call grammar requires a loaded tokenizer.");
        SamplingConfig result = config.Clone();
        result.Grammar = plan.NewConstraint(tokenizer, thinking);
        return result;
    }

    /// <summary>Whether the reply runs through the family's output parser: reasoning or tool calls to
    /// separate, or a family whose replies always need it.</summary>
    private bool UsesParser(MessagesRequest request, List<ToolFunction>? tools, SamplingConfig sampling)
        => request.Think || tools is { Count: > 0 }
            || OutputParserFactory.IsAlwaysRequired(_svc.Architecture, _svc.ChatTemplate, sampling);

    // ---- Non-streaming ------------------------------------------------------

    private async Task CompleteAsync(HttpContext ctx, string requestId, MessagesRequest request,
        List<ChatMessage> inferenceMessages, List<ToolFunction>? tools, SamplingConfig sampling,
        SkillRequestPlan? skillPlan, TextLoraAdapter? lora, ILogger logger)
    {
        bool useParser = UsesParser(request, tools, sampling);
        var collector = new ChatStreamCollector();
        int promptTokens = 0, evalTokens = 0, reusedTokens = 0;
        string? finishReason = null, stopSequence = null;

        await foreach (ChatStreamUpdate update in _svc.ChatStreamWithSkillsAsync(inferenceMessages, request.MaxTokens,
            ctx.RequestAborted, sampling, tools, request.Think, skillPlan, logger, lora, request.ThinkingBudget).ConfigureAwait(false))
        {
            if (!update.Done)
            {
                collector.Add(update);
                continue;
            }
            promptTokens = update.PromptTokens;
            evalTokens = update.EvalTokens;
            reusedTokens = update.KvCacheReusedTokens;
            finishReason = update.FinishReason;
            stopSequence = update.StopSequence;
        }

        var content = new List<object>();
        IReadOnlyList<ToolCall> toolCalls = Array.Empty<ToolCall>();
        if (useParser || collector.IsParsed)
        {
            ParsedOutput parsed = collector.Resolve(_svc.Architecture, request.Think, tools,
                FinishReasonMapper.IsTruncated(finishReason));
            if (!string.IsNullOrEmpty(parsed.Thinking))
                content.Add(AnthropicResponseFactory.ThinkingBlock(parsed.Thinking,
                    AnthropicResponseFactory.ThinkingSignature(parsed.Thinking)));
            if (!string.IsNullOrEmpty(parsed.Content))
                content.Add(AnthropicResponseFactory.TextBlock(parsed.Content));
            toolCalls = AllowedCalls(parsed.ToolCalls, request.DisableParallelToolUse);
            foreach (ToolCall call in toolCalls)
                content.Add(AnthropicResponseFactory.ToolUseBlock(AnthropicResponseFactory.NewToolUseId(), call));
        }
        else
        {
            string text = collector.PlainText();
            if (text.Length > 0)
                content.Add(AnthropicResponseFactory.TextBlock(text));
        }
        // A reply with nothing to say still has a (empty) text block: clients read content[0].
        if (content.Count == 0)
            content.Add(AnthropicResponseFactory.TextBlock(string.Empty));

        string stopReason = FinishReasonMapper.ToAnthropicStopReason(finishReason, toolCalls.Count > 0, stopSequence);
        object message = AnthropicResponseFactory.Message(requestId, request.Model, content, stopReason,
            stopReason == FinishReasonMapper.AnthropicStopSequence ? stopSequence : null,
            promptTokens, evalTokens, reusedTokens);

        ctx.Response.ContentType = "application/json; charset=utf-8";
        await ctx.Response.WriteAsync(JsonSerializer.Serialize(message), ctx.RequestAborted).ConfigureAwait(false);
    }

    /// <summary>The calls a reply may carry: all of them, or the first with
    /// <c>disable_parallel_tool_use</c>.</summary>
    private static IReadOnlyList<ToolCall> AllowedCalls(IReadOnlyList<ToolCall>? calls, bool disableParallel)
    {
        if (calls is not { Count: > 0 })
            return Array.Empty<ToolCall>();
        return disableParallel ? new[] { calls[0] } : calls;
    }

    // ---- Streaming ----------------------------------------------------------

    private async Task StreamAsync(HttpContext ctx, string requestId, MessagesRequest request,
        List<ChatMessage> inferenceMessages, List<ToolFunction>? tools, SamplingConfig sampling,
        SkillRequestPlan? skillPlan, TextLoraAdapter? lora, ILogger logger)
    {
        SseWriter.ApplyHeaders(ctx.Response);
        var events = new AnthropicEventStream(ctx.Response, requestId, request.Model, request.DisableParallelToolUse,
            ctx.RequestAborted);

        IOutputParser? parser = null;
        if (UsesParser(request, tools, sampling))
        {
            parser = OutputParserFactory.Create(_svc.Architecture);
            parser.Init(request.Think, tools);
            // Deltas cannot be taken back (IOutputParser.StreamWithoutHolding).
            parser.StreamWithoutHolding();
        }

        bool preParsed = false;
        int promptTokens = 0, evalTokens = 0, reusedTokens = 0;
        string? finishReason = null, stopSequence = null;

        await foreach (ChatStreamUpdate update in _svc.ChatStreamWithSkillsAsync(inferenceMessages, request.MaxTokens,
            ctx.RequestAborted, sampling, tools, request.Think, skillPlan, logger, lora, request.ThinkingBudget).ConfigureAwait(false))
        {
            if (update.Done)
            {
                promptTokens = update.PromptTokens;
                evalTokens = update.EvalTokens;
                reusedTokens = update.KvCacheReusedTokens;
                finishReason = update.FinishReason;
                stopSequence = update.StopSequence;
                continue;
            }

            // The prompt is prepared once anything arrives: the message starts (a prompt that
            // does not fit is still an HTTP 400 until then, PromptOverflowMiddleware), and an
            // idle stretch from here on (a parser holding text, a tool running) sends pings.
            await events.StartAsync().ConfigureAwait(false);
            await events.PingIfIdleAsync(KeepAliveInterval).ConfigureAwait(false);

            if (update.RawGenerationSuffix != null)
            {
                parser?.SetGenerationPromptSuffix(update.RawGenerationSuffix);
                if (string.IsNullOrEmpty(update.Piece))
                    continue;
            }
            if (update.IsParsed)
            {
                // Already separated by the skills loop: content, reasoning and the calls the client must run.
                preParsed = true;
                await events.ThinkingAsync(update.ThinkingPiece).ConfigureAwait(false);
                await events.TextAsync(update.Piece).ConfigureAwait(false);
                await events.ToolUsesAsync(update.ParsedToolCalls).ConfigureAwait(false);
                continue;
            }
            if (parser != null)
            {
                await events.ParsedAsync(parser.Add(update.Piece, false)).ConfigureAwait(false);
                continue;
            }
            await events.TextAsync(update.Piece).ConfigureAwait(false);
        }

        if (parser != null && !preParsed)
        {
            await events.ParsedAsync(parser.Add(string.Empty, true), FinishReasonMapper.IsTruncated(finishReason)).ConfigureAwait(false);
        }

        string stopReason = FinishReasonMapper.ToAnthropicStopReason(finishReason, events.ToolUseCount > 0, stopSequence);
        await events.FinishAsync(stopReason, stopReason == FinishReasonMapper.AnthropicStopSequence ? stopSequence : null,
            promptTokens, evalTokens, reusedTokens).ConfigureAwait(false);
    }

    /// <summary>
    /// Writes one message as Anthropic's event stream: <c>message_start</c> once, then one content
    /// block at a time (a run of reasoning is a <c>thinking</c> block, a run of answer text a
    /// <c>text</c> block, each call a <c>tool_use</c> block whose input is one
    /// <c>input_json_delta</c>), then <c>message_delta</c> and <c>message_stop</c>. A call's
    /// block starts when the model has written the call's name and gets its input when the call
    /// is complete (<see cref="StreamedToolCalls"/>); a call cut off before that is a block
    /// with no input, in a message whose stop reason is not <c>tool_use</c> on its account.
    /// </summary>
    private sealed class AnthropicEventStream(HttpResponse response, string id, string model, bool disableParallel,
        CancellationToken cancellationToken)
    {
        private const string ToolUse = "tool_use";
        private bool _started;
        private int _nextIndex;
        private int _openIndex = -1;
        private string? _openType;
        private readonly StringBuilder _thinking = new();
        private readonly StreamedToolCalls _calls = new(AnthropicResponseFactory.NewToolUseId);

        /// <summary>The calls whose input was written: the ones a client can run.</summary>
        public int ToolUseCount { get; private set; }

        public async Task StartAsync()
        {
            if (_started)
                return;
            _started = true;
            await WriteAsync("message_start", AnthropicResponseFactory.MessageStart(id, model)).ConfigureAwait(false);
        }

        public async Task PingIfIdleAsync(TimeSpan interval)
        {
            if (_started && StreamKeepAlive.IsDue(response, interval))
                await WriteAsync("ping", AnthropicResponseFactory.Ping()).ConfigureAwait(false);
        }

        public async Task TextAsync(string? text)
        {
            if (string.IsNullOrEmpty(text))
                return;
            int index = await OpenAsync("text", AnthropicResponseFactory.TextBlock(string.Empty)).ConfigureAwait(false);
            await WriteAsync("content_block_delta", AnthropicResponseFactory.TextDelta(index, text)).ConfigureAwait(false);
        }

        public async Task ThinkingAsync(string? thinking)
        {
            if (string.IsNullOrEmpty(thinking))
                return;
            int index = await OpenAsync("thinking", AnthropicResponseFactory.ThinkingBlock(string.Empty, string.Empty)).ConfigureAwait(false);
            _thinking.Append(thinking);
            await WriteAsync("content_block_delta", AnthropicResponseFactory.ThinkingDelta(index, thinking)).ConfigureAwait(false);
        }

        /// <summary>One result of the output parser, in the order it happened: the end of the
        /// call that was open, then reasoning and text, then whole calls, then a call the model
        /// has begun.</summary>
        /// <param name="truncated">See <see cref="StreamedToolCalls.Observe"/>.</param>
        public async Task ParsedAsync(ParsedOutput parsed, bool truncated = false)
        {
            StreamedToolCalls.Steps steps = _calls.Observe(parsed, truncated);
            if (steps.Closed is { } closed)
            {
                if (_openType != ToolUse)
                {
                    // Its block was never opened (a second call under disable_parallel_tool_use).
                    if (closed.Step == StreamedToolCallStep.Arguments)
                        await ToolUsesAsync(new[] { closed.Call! }).ConfigureAwait(false);
                }
                else
                {
                    if (closed.Step == StreamedToolCallStep.Arguments)
                    {
                        await WriteAsync("content_block_delta", AnthropicResponseFactory.InputJsonDelta(_openIndex,
                            AnthropicResponseFactory.ToolInputJson(closed.Call!))).ConfigureAwait(false);
                        ToolUseCount++;
                    }
                    await CloseAsync().ConfigureAwait(false);
                }
            }
            await ThinkingAsync(parsed.Thinking).ConfigureAwait(false);
            await TextAsync(parsed.Content).ConfigureAwait(false);
            foreach (StreamedToolCall whole in steps.Whole)
                await ToolUsesAsync(new[] { whole.Call! }).ConfigureAwait(false);
            if (steps.Opened is { } opened && !(disableParallel && ToolUseCount > 0))
            {
                await CloseAsync().ConfigureAwait(false);
                await StartAsync().ConfigureAwait(false);
                _openIndex = _nextIndex++;
                _openType = ToolUse;
                var block = new { type = "tool_use", id = opened.Id, name = opened.Name, input = new { } };
                await WriteAsync("content_block_start", AnthropicResponseFactory.ContentBlockStart(_openIndex, block)).ConfigureAwait(false);
            }
        }

        public async Task ToolUsesAsync(IReadOnlyList<ToolCall>? calls)
        {
            if (calls == null)
                return;
            foreach (ToolCall call in calls)
            {
                if (disableParallel && ToolUseCount > 0)
                    return;
                await CloseAsync().ConfigureAwait(false);
                await StartAsync().ConfigureAwait(false);
                int index = _nextIndex++;
                var block = new { type = "tool_use", id = AnthropicResponseFactory.NewToolUseId(), name = call.Name, input = new { } };
                await WriteAsync("content_block_start", AnthropicResponseFactory.ContentBlockStart(index, block)).ConfigureAwait(false);
                await WriteAsync("content_block_delta",
                    AnthropicResponseFactory.InputJsonDelta(index, AnthropicResponseFactory.ToolInputJson(call))).ConfigureAwait(false);
                await WriteAsync("content_block_stop", AnthropicResponseFactory.ContentBlockStop(index)).ConfigureAwait(false);
                ToolUseCount++;
            }
        }

        public async Task FinishAsync(string stopReason, string? stopSequence, int promptTokens, int outputTokens, int cacheReadTokens)
        {
            await StartAsync().ConfigureAwait(false);
            // A reply with nothing to say still has a (empty) text block, as the non-streamed one does.
            if (_nextIndex == 0)
                await OpenAsync("text", AnthropicResponseFactory.TextBlock(string.Empty)).ConfigureAwait(false);
            await CloseAsync().ConfigureAwait(false);
            await WriteAsync("message_delta", AnthropicResponseFactory.MessageDelta(stopReason, stopSequence,
                promptTokens, outputTokens, cacheReadTokens)).ConfigureAwait(false);
            await WriteAsync("message_stop", AnthropicResponseFactory.MessageStop()).ConfigureAwait(false);
        }

        /// <summary>The index of the open block of <paramref name="type"/>, opening it (and closing
        /// another) when it is not the one open.</summary>
        private async Task<int> OpenAsync(string type, object emptyBlock)
        {
            if (_openType == type)
                return _openIndex;
            await CloseAsync().ConfigureAwait(false);
            await StartAsync().ConfigureAwait(false);
            _openIndex = _nextIndex++;
            _openType = type;
            await WriteAsync("content_block_start", AnthropicResponseFactory.ContentBlockStart(_openIndex, emptyBlock)).ConfigureAwait(false);
            return _openIndex;
        }

        private async Task CloseAsync()
        {
            if (_openType == null)
                return;
            if (_openType == "thinking")
            {
                await WriteAsync("content_block_delta", AnthropicResponseFactory.SignatureDelta(_openIndex,
                    AnthropicResponseFactory.ThinkingSignature(_thinking.ToString()))).ConfigureAwait(false);
                _thinking.Clear();
            }
            await WriteAsync("content_block_stop", AnthropicResponseFactory.ContentBlockStop(_openIndex)).ConfigureAwait(false);
            _openType = null;
            _openIndex = -1;
        }

        private Task WriteAsync(string name, object payload)
            => SseWriter.WriteNamedEventAsync(response, name, payload, cancellationToken);
    }

    // ---- POST /v1/messages/count_tokens ----------------------------------------

    public async Task CountTokensAsync(HttpContext ctx)
    {
        ILogger logger = _loggerFactory.CreateLogger("TensorSharp.Server.Anthropic.CountTokens");
        if (await ReadBodyAsync(ctx).ConfigureAwait(false) is not { } body)
            return;

        MessagesRequest request;
        try
        {
            request = ParseRequest(body, logger, counting: true);
        }
        catch (RequestRejected ex)
        {
            await WriteErrorAsync(ctx, ex.Status, ex.Message).ConfigureAwait(false);
            return;
        }
        catch (UploadLimitExceededException ex)
        {
            await WriteErrorAsync(ctx, ex.StatusCode, ex.Message).ConfigureAwait(false);
            return;
        }
        catch (JsonException ex)
        {
            await WriteErrorAsync(ctx, 400, ex.Message).ConfigureAwait(false);
            return;
        }

        if (!HostedModelGuard.TryEnsureHostedModelLoaded(_svc, request.Model,
                _options.StartupModelPath, _options.StartupMmProjPath, _options.DefaultBackend, out string loadError))
        {
            await WriteErrorAsync(ctx, 404, loadError).ConfigureAwait(false);
            return;
        }
        if (_svc.CountPromptTokens(request.Messages, request.Tools, request.Think) is not { } count)
        {
            await WriteErrorAsync(ctx, 503, "The hosted model is not loaded.").ConfigureAwait(false);
            return;
        }
        await ctx.Response.WriteAsJsonAsync(new { input_tokens = count }, ctx.RequestAborted).ConfigureAwait(false);
    }

    // ---- GET /v1/models ---------------------------------------------------------

    /// <summary>The hosted model as Anthropic's model list.</summary>
    public IResult ListModels()
    {
        object[] data = string.IsNullOrWhiteSpace(_options.StartupModelPath)
            ? Array.Empty<object>()
            : new[] { ModelInfo(_options.StartupModelPath) };
        string? id = data.Length > 0 ? ModelId(_options.StartupModelPath) : null;
        return Results.Json(new { data, has_more = false, first_id = id, last_id = id });
    }

    /// <summary>One model (<c>GET /v1/models/{model_id}</c>) in Anthropic's shape, or its 404.</summary>
    public IResult GetModel(string modelId)
    {
        if (string.IsNullOrWhiteSpace(_options.StartupModelPath)
            || !HostedModelGuard.MatchesHostedFileRequest(modelId, _options.StartupModelPath, allowBareModelId: true))
            return Results.Json(AnthropicResponseFactory.Error("not_found_error", $"model: {modelId}"), statusCode: 404);
        return Results.Json(ModelInfo(_options.StartupModelPath));
    }

    private static string ModelId(string path) => Path.GetFileNameWithoutExtension(path);

    private static object ModelInfo(string path)
    {
        string id = ModelId(path);
        return new
        {
            type = "model",
            id,
            display_name = id,
            created_at = ModelCreated(path).ToString("yyyy-MM-ddTHH:mm:ssZ", System.Globalization.CultureInfo.InvariantCulture),
        };
    }

    /// <summary>When the hosted model file was written (UTC), or the Unix epoch when that is unknown.</summary>
    internal static DateTimeOffset ModelCreated(string path)
    {
        try
        {
            var file = new FileInfo(path);
            if (file.Exists)
                return new DateTimeOffset(file.LastWriteTimeUtc, TimeSpan.Zero);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
        }
        return DateTimeOffset.UnixEpoch;
    }

    // ---- Errors -----------------------------------------------------------------

    internal static Task WriteErrorAsync(HttpContext ctx, int status, string message)
    {
        ctx.Response.StatusCode = status;
        return ctx.Response.WriteAsJsonAsync(AnthropicResponseFactory.Error(AnthropicResponseFactory.ErrorType(status), message));
    }
}
