// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Knowledge;
using TensorSharp.Server.Knowledge;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.RequestParsers;
using TensorSharp.Server.Responses;
using TensorSharp.Server.ResponseSerializers;
using TensorSharp.Server.Skills;
using TensorSharp.Server.StreamingWriters;

namespace TensorSharp.Server.ProtocolAdapters;

/// <summary>
/// Implements the OpenAI-compatible Responses surface
/// (<c>POST /v1/responses</c> and <c>GET /v1/responses/{id}</c>).
///
/// This is a stateless MVP: <c>previous_response_id</c> conversation
/// chaining is rejected outright (there is no cross-request session to
/// chain against), and <c>store</c> only controls whether the completed
/// response is cached in <see cref="IResponsesStore"/> for later retrieval
/// by id, not whether it is used as future context. Internal code-tool rounds
/// share one temporary request workspace, which is deleted before this method
/// returns and never becomes cross-request state.
/// </summary>
public sealed partial class OpenAIResponsesAdapter
{
    private readonly ModelService _svc;
    private readonly KnowledgeStore? _knowledge;
    private readonly ServerHostingOptions _options;
    private readonly UploadStoragePolicy _uploads;
    private readonly SkillRegistry _skills;
    private readonly ICodeRunner? _codeRunner;
    private readonly SessionWorkspaceManager _workspaces;
    private readonly ILoggerFactory _loggerFactory;
    private readonly IResponsesStore _store;

    /// <summary>How long a stream may go without a byte before it is sent a keep-alive
    /// (see <see cref="StreamKeepAlive"/>). Settable for tests.</summary>
    internal TimeSpan KeepAliveInterval { get; init; } = StreamKeepAlive.DefaultInterval;

    public OpenAIResponsesAdapter(
        ModelService svc,
        ServerHostingOptions options,
        UploadStoragePolicy uploads,
        SkillRegistry skills,
        ICodeRunner? codeRunner,
        SessionWorkspaceManager workspaces,
        ILoggerFactory loggerFactory,
        IResponsesStore store)
        : this(svc, options, uploads, skills, codeRunner, workspaces, loggerFactory, store, null) { }

    public OpenAIResponsesAdapter(
        ModelService svc,
        ServerHostingOptions options,
        UploadStoragePolicy uploads,
        SkillRegistry skills,
        ICodeRunner? codeRunner,
        SessionWorkspaceManager workspaces,
        ILoggerFactory loggerFactory,
        IResponsesStore store,
        KnowledgeStore? knowledge = null)
    {
        _knowledge = knowledge;
        _svc = svc ?? throw new ArgumentNullException(nameof(svc));
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _uploads = uploads ?? throw new ArgumentNullException(nameof(uploads));
        _skills = skills ?? throw new ArgumentNullException(nameof(skills));
        _codeRunner = codeRunner;
        _workspaces = workspaces;
        _loggerFactory = loggerFactory ?? throw new ArgumentNullException(nameof(loggerFactory));
        _store = store ?? throw new ArgumentNullException(nameof(store));
    }

    public async Task CreateResponseAsync(HttpContext ctx)
    {
        var logger = _loggerFactory.CreateLogger("TensorSharp.Server.OpenAI.Responses");
        var body = await JsonSerializer.DeserializeAsync<JsonElement>(ctx.Request.Body).ConfigureAwait(false);

        if (!body.TryGetProperty("model", out var modelProp) || string.IsNullOrWhiteSpace(modelProp.GetString()))
        {
            logger.LogWarning(LogEventIds.HttpRequestRejected, "/v1/responses rejected: missing 'model'");
            await WriteErrorAsync(ctx, 400, "model is required").ConfigureAwait(false);
            return;
        }
        string? modelName = modelProp.GetString();

        if (!body.TryGetProperty("input", out var inputEl) ||
            (inputEl.ValueKind != JsonValueKind.String && inputEl.ValueKind != JsonValueKind.Array))
        {
            logger.LogWarning(LogEventIds.HttpRequestRejected, "/v1/responses rejected: missing 'input' (model={Model})", modelName);
            await WriteErrorAsync(ctx, 400, "input is required and must be a string or an array").ConfigureAwait(false);
            return;
        }

        if (body.TryGetProperty("previous_response_id", out var prevIdEl) &&
            prevIdEl.ValueKind == JsonValueKind.String && !string.IsNullOrEmpty(prevIdEl.GetString()))
        {
            await WriteErrorAsync(ctx, 400, "previous_response_id is not supported; this server is stateless per-request").ConfigureAwait(false);
            return;
        }

        string? instructions = body.TryGetProperty("instructions", out var instrProp) && instrProp.ValueKind == JsonValueKind.String
            ? instrProp.GetString()
            : null;

        bool stream = body.TryGetProperty("stream", out var streamProp) && streamProp.ValueKind == JsonValueKind.True;
        bool store = !body.TryGetProperty("store", out var storeProp) || storeProp.ValueKind != JsonValueKind.False;

        int? requestedOutputTokens = null;
        if (body.TryGetProperty("max_output_tokens", out var motProp) &&
            motProp.ValueKind != JsonValueKind.Null && motProp.ValueKind != JsonValueKind.Undefined)
        {
            if (motProp.ValueKind != JsonValueKind.Number || !motProp.TryGetInt32(out int parsedOutputTokens))
            {
                logger.LogWarning(LogEventIds.HttpRequestRejected,
                    "/v1/responses rejected: max_output_tokens must be an integer (model={Model})", modelName);
                await WriteErrorAsync(ctx, 400, "max_output_tokens must be an integer").ConfigureAwait(false);
                return;
            }
            requestedOutputTokens = parsedOutputTokens;
        }

        // No request limit means the server's --max-tokens, not a
        // hard-coded 200 that silently ignored the operator's config.
        int maxOutputTokens = _options.ResolveMaxTokens(requestedOutputTokens);

        if (!SamplingConfigParser.TryValidateIgnoreEos(body, out string ignoreEosError))
        {
            logger.LogWarning(LogEventIds.HttpRequestRejected,
                "/v1/responses rejected: {Error} (model={Model})", ignoreEosError, modelName);
            await WriteErrorAsync(ctx, 400, ignoreEosError).ConfigureAwait(false);
            return;
        }
        var samplingConfig = SamplingConfigParser.ParseOpenAI(body, _options.SamplingDefaultsFor(_svc.Model));
        // A spoken response (modalities with "audio"), as /v1/chat/completions takes it.
        SpeechReplyRequest? speech = SpeechReplyRequest.Parse(body, stream, out string? speechError);
        speechError ??= speech?.Refusal(_svc.SpeechOutputModel, _svc.Architecture);
        if (speechError != null)
        {
            logger.LogWarning(LogEventIds.HttpRequestRejected, "/v1/responses rejected: {Error} (model={Model})", speechError, modelName);
            await WriteErrorAsync(ctx, 400, speechError).ConfigureAwait(false);
            return;
        }
        var knowledge = await KnowledgeProtocolRequest.ParseAsync(ctx, body, _knowledge, _svc.ContextTokens,
            reranker: _svc.CreateKnowledgeReranker()).ConfigureAwait(false);
        if (knowledge == null) return;
        List<ChatMessage> messages;
        try
        {
            messages = ChatMessageParser.ParseResponsesInput(inputEl, instructions, _uploads, logger, _svc.Architecture,
                _svc.IsAudioEncoderLoaded);
        }
        catch (UploadLimitExceededException ex)
        {
            logger.LogWarning(LogEventIds.UploadRejected,
                "/v1/responses attachment rejected: {Reason}", ex.Message);
            await WriteErrorAsync(ctx, ex.StatusCode, ex.Message).ConfigureAwait(false);
            return;
        }
        catch (JsonException ex)
        {
            await WriteErrorAsync(ctx, 400, ex.Message).ConfigureAwait(false);
            return;
        }
        var tools = ToolFunctionParser.ParseOpenAIResponses(body);
        bool toolsDisabled = body.TryGetProperty("tool_choice", out var toolChoice)
            && toolChoice.ValueKind == JsonValueKind.String && toolChoice.GetString() == "none";
        if (toolsDisabled) tools = null;
        // Same contract as /v1/chat/completions: a block-diffusion model has no
        // tool-call loop, so tools are refused up front rather than answered with prose.
        if (_svc.IsDiffusionModel && tools is { Count: > 0 })
        {
            logger.LogWarning(LogEventIds.HttpRequestRejected, "/v1/responses rejected: tools on a diffusion model");
            await WriteErrorAsync(ctx, 400,
                "The loaded model generates by block diffusion and has no tool-call channel; remove tools from the request.")
                .ConfigureAwait(false);
            return;
        }
        // A `reasoning` object asks for thinking, except at OpenAI's "none" level, which asks
        // not to reason (Microsoft.Extensions.AI sends ReasoningEffort.None so).
        bool enableThinking = body.TryGetProperty("reasoning", out var reasoningEl) && reasoningEl.ValueKind == JsonValueKind.Object
            && !ReasoningEffortParser.AsksNotToReason(body);
        // `reasoning.effort` is the Responses API spelling of reasoning_effort.
        if (!ReasoningEffortParser.TryParse(body, out string? reasoningEffort, out string? reasoningEffortError))
        {
            await WriteErrorAsync(ctx, 400, reasoningEffortError!).ConfigureAwait(false);
            return;
        }
        samplingConfig.ReasoningEffort = reasoningEffort;
        var requestedSkills = SkillSelectionParser.Parse(body);
        if (speech != null)
        {
            string? conflict = tools is { Count: > 0 } ? "tools"
                : body.TryGetProperty("text", out var textFormat) && textFormat.ValueKind == JsonValueKind.Object && textFormat.TryGetProperty("format", out _) ? "text.format"
                : enableThinking ? "reasoning"
                : requestedSkills is { Count: > 0 } ? "skills"
                : knowledge.Enabled ? "knowledge retrieval"
                : null;
            if (conflict != null)
            {
                await WriteErrorAsync(ctx, 400, $"A spoken response (modalities with \"audio\") is not combined with {conflict}: ask for modalities [\"text\"] for that.")
                    .ConfigureAwait(false);
                return;
            }
            await SpeechResponseAsync(ctx, OpenAIResponsesFactory.NewResponseId(), modelName!, instructions, maxOutputTokens, messages,
                samplingConfig, speech, stream, store, logger).ConfigureAwait(false);
            return;
        }

        string requestId = OpenAIResponsesFactory.NewResponseId();
        // gen_ai.response.id on the HTTP server span (see OpenAIChatAdapter for why there) —
        // except for a stored response with content capture off: GET /v1/responses/{id} returns
        // a stored response, model output included, to anyone who has the id, so the id is a key
        // to the content and stays out of telemetry like the content itself.
        if (!store || TensorSharp.Runtime.Telemetry.TensorSharpTelemetry.CaptureMessageContent)
            ServerSpan.SetResponseId(ctx, requestId);

        string lastUserContent = LoggingExtensions.SanitizeForLogFull(messages.LastOrDefault(m => m.Role == "user")?.Content ?? string.Empty);
        if (logger.IsEnabled(LogLevel.Information))
            logger.LogInformation(LogEventIds.ChatStarted,
                "/v1/responses request: id={ResponseId} model={Model} stream={Stream} maxOutputTokens={MaxOutputTokens} messages={Messages} tools={Tools} skills={Skills} thinking={Thinking} userInput=\"{LastUser}\"",
                store ? LogContent.Of(requestId) : requestId, modelName, stream, maxOutputTokens, messages.Count, tools?.Count ?? 0,
                requestedSkills?.Count ?? 0, enableThinking, LogContent.Of(lastUserContent));

        if (requestedSkills is { Count: > 0 } && !_options.SkillsEnabled)
        {
            logger.LogWarning(LogEventIds.HttpRequestRejected,
                "/v1/responses rejected: skills requested but disabled (id={ResponseId})", requestId);
            await WriteErrorAsync(ctx, 400, "Agent skills are disabled on this server (--no-skills).").ConfigureAwait(false);
            return;
        }

        if (!OpenAIResponseFormatParser.TryParseResponsesText(body, out StructuredOutputFormat? responseFormat, out string? formatError))
        {
            logger.LogWarning(LogEventIds.HttpRequestRejected, "/v1/responses text.format invalid: {Error} (id={ResponseId})", formatError, requestId);
            await WriteErrorAsync(ctx, 400, formatError).ConfigureAwait(false);
            return;
        }

        // The compatibility check sees the CLIENT's tools only; the built-in skill
        // tools are added after it, and are suppressed entirely for a structured
        // request (see SkillRequestPlan.Create's allowTools).
        if (responseFormat != null && !await ValidateStructuredOutputCompatibilityAsync(ctx, responseFormat, enableThinking, tools).ConfigureAwait(false))
            return;

        // An API request gets this host's own tools (skills, the shell, sub-agents, MCP servers) only when
        // it asks for them, with or without tools of its own (SkillRequestPlan.Create's hostToolsOnRequestOnly).
        bool? requestedDiscovery = SkillSelectionParser.ParseDiscovery(body);
        using RequestWorkspaceLease? workspaceLease = RequestWorkspaceLease.Acquire(
            _workspaces, _codeRunner, _svc.Architecture, allowTools: responseFormat == null && !toolsDisabled
                && SkillRequestPlan.ClientRequestsSkills(requestedSkills, requestedDiscovery));

        var skillPlan = SkillRequestPlan.Create(
            _skills, requestedSkills, requestedDiscovery, tools,
            _svc.Architecture, _svc.ContextTokens, _options, out var unknownSkills,
            allowTools: responseFormat == null && !toolsDisabled, codeRunner: _codeRunner,
            workspace: workspaceLease?.Workspace, logger: logger,
            multiAgent: SkillSelectionParser.ParseMultiAgent(body),
            mcpServers: SkillSelectionParser.ParseMcpServers(body), knowledge: knowledge.Scope,
            hostToolsOnRequestOnly: true);
        // An append-only stream: the loop's parsers stream as the adapter's own parser does. A whole
        // reply: a round cut short reads as its stream would, as the adapter's own parse does.
        if (skillPlan != null)
        {
            skillPlan.ClientStreamsAppendOnly = stream;
            skillPlan.ClientReadsWholeReply = !stream;
        }

        knowledge.Plan = skillPlan;

        if (unknownSkills.Count > 0)
        {
            logger.LogWarning(LogEventIds.HttpRequestRejected,
                "/v1/responses rejected: unknown skills {Unknown} (id={ResponseId})",
                string.Join(",", unknownSkills), requestId);
            await WriteErrorAsync(ctx, 400,
                $"No skill called '{unknownSkills[0]}' is installed. GET /v1/skills lists what this server has.").ConfigureAwait(false);
            return;
        }

        var effectiveTools = skillPlan?.Tools ?? tools;
        var inferenceMessages = StructuredOutputPrompt.Apply(messages, responseFormat);
        if (skillPlan != null)
        {
            inferenceMessages = skillPlan.Apply(inferenceMessages);
            if (logger.IsEnabled(LogLevel.Information))
                logger.LogInformation(LogEventIds.SkillSelected,
                    "/v1/responses skills: id={ResponseId} selected={Selected} announced={Announced} inlined={Inlined} catalog={Catalog} tools={ToolsOffered}",
                    store ? LogContent.Of(requestId) : requestId, skillPlan.DescribeSelection(), skillPlan.Prompt.Deferred.Count,
                    skillPlan.Prompt.Inlined.Count,
                    skillPlan.Prompt.Catalog.Count, skillPlan.ToolsOffered);
        }

        // LoRA: resolved once, before any output, and carried by this request alone (see
        // OpenAIChatAdapter; null is the base model, as when omitted). A request that cannot
        // run with its adapter gets a 400.
        TextLoraAdapter? lora = null;
        if (body.TryGetProperty("lora", out var loraProp) && loraProp.ValueKind != JsonValueKind.Null)
        {
            if (loraProp.ValueKind != JsonValueKind.String)
            {
                logger.LogWarning(LogEventIds.HttpRequestRejected,
                    "/v1/responses rejected: 'lora' must be a string (id={ResponseId})", requestId);
                await WriteErrorAsync(ctx, 400, "lora must be a string naming a loaded adapter, or \"none\"").ConfigureAwait(false);
                return;
            }

            if (!_svc.TryResolveLoraRequest(loraProp.GetString(), out lora, out LoraRequestError? loraError))
            {
                logger.LogWarning(LogEventIds.HttpRequestRejected,
                    "/v1/responses rejected: {LoraError} (id={ResponseId})", loraError!.Message, requestId);
                ctx.Response.StatusCode = 400;
                await ctx.Response.WriteAsJsonAsync(new { error = loraError.ToOpenAIError() }).ConfigureAwait(false);
                return;
            }
            if (lora != null)
                logger.LogInformation(LogEventIds.ChatStarted,
                    "/v1/responses lora: id={ResponseId} adapter={Adapter}", store ? LogContent.Of(requestId) : requestId, lora.Id);
        }

        inferenceMessages = await knowledge.PrepareAsync(ctx, inferenceMessages, skillPlan?.ToolsOffered == true,
            completeDocumentFits: candidate => _svc.KnowledgePromptFits(candidate, maxOutputTokens, effectiveTools, enableThinking)).ConfigureAwait(false);
        if (inferenceMessages == null) return;

        if (stream)
        {
            await StreamResponseAsync(ctx, requestId, modelName!, instructions, maxOutputTokens,
                inferenceMessages, samplingConfig, effectiveTools, enableThinking, responseFormat, store,
                skillPlan, logger, knowledge, lora).ConfigureAwait(false);
        }
        else
        {
            await CompleteSyncAsync(ctx, requestId, modelName!, instructions, maxOutputTokens,
                inferenceMessages, samplingConfig, effectiveTools, enableThinking, responseFormat, store,
                skillPlan, logger, knowledge, lora).ConfigureAwait(false);
        }
    }

    public async Task GetResponseAsync(HttpContext ctx, string id)
    {
        if (_store.TryGet(id, out var stored))
        {
            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync(stored.Json, ctx.RequestAborted).ConfigureAwait(false);
            return;
        }

        await WriteErrorAsync(ctx, 404, $"No response found with id '{id}'.").ConfigureAwait(false);
    }

    // ---- Validation ------------------------------------------------------

    private static async Task<bool> ValidateStructuredOutputCompatibilityAsync(
        HttpContext ctx,
        StructuredOutputFormat responseFormat,
        bool enableThinking,
        List<ToolFunction>? tools)
    {
        if (enableThinking)
        {
            await WriteErrorAsync(ctx, 400, "text.format cannot be combined with reasoning").ConfigureAwait(false);
            return false;
        }

        if (tools != null && tools.Count > 0)
        {
            await WriteErrorAsync(ctx, 400, "text.format cannot be combined with tools").ConfigureAwait(false);
            return false;
        }

        var schemaValidation = StructuredOutputValidator.ValidateSchema(responseFormat);
        if (!schemaValidation.IsValid)
        {
            await WriteErrorAsync(ctx, 400, schemaValidation.ErrorMessage, schemaValidation.Errors).ConfigureAwait(false);
            return false;
        }

        return true;
    }

    // ---- Non-streaming ---------------------------------------------------

    private async Task CompleteSyncAsync(
        HttpContext ctx,
        string requestId,
        string modelName,
        string? instructions,
        int maxOutputTokens,
        List<ChatMessage> inferenceMessages,
        SamplingConfig samplingConfig,
        List<ToolFunction>? tools,
        bool enableThinking,
        StructuredOutputFormat? responseFormat,
        bool store,
        SkillRequestPlan? skillPlan,
        ILogger skillLogger,
        KnowledgeProtocolRequest knowledge,
        TextLoraAdapter? lora)
    {
        if (!HostedModelGuard.TryEnsureHostedModelLoaded(_svc, modelName,
                _options.StartupModelPath, _options.StartupMmProjPath, _options.DefaultBackend, out string loadError))
        {
            await WriteErrorAsync(ctx, 404, loadError).ConfigureAwait(false);
            return;
        }

        var collector = new ChatStreamCollector();
        int promptTokens = 0, evalTokens = 0, kvReusedTokens = 0, reasoningTokens = 0;
        string? pipelineFinishReason = null;

        await foreach (var update
            in _svc.ChatStreamWithSkillsAsync(inferenceMessages, maxOutputTokens, ctx.RequestAborted, samplingConfig, tools, enableThinking, skillPlan, skillLogger, lora).ConfigureAwait(false))
        {
            knowledge.Observe(update);
            if (!update.Done)
            {
                collector.Add(update);
            }
            else
            {
                promptTokens = update.PromptTokens;
                evalTokens = update.EvalTokens;
                kvReusedTokens = update.KvCacheReusedTokens;
                reasoningTokens = update.ReasoningTokens;
                pipelineFinishReason = update.FinishReason;
            }
        }

        // This API has no finish_reason: a response cut short by the output-token
        // budget is reported as status "incomplete" with incomplete_details.reason
        // "max_output_tokens".
        var (status, incompleteReason) = FinishReasonMapper.ToResponsesStatus(pipelineFinishReason);
        string itemStatus = status == FinishReasonMapper.ResponsesIncomplete ? "incomplete" : "completed";

        string rawOutput = collector.PlainText();
        bool useParser = enableThinking || (tools != null && tools.Count > 0) || OutputParserFactory.IsAlwaysRequired(_svc.Architecture, _svc.ChatTemplate);
        var output = new List<object>();

        if (responseFormat != null)
        {
            var normalized = StructuredOutputValidator.NormalizeOutput(rawOutput, responseFormat);
            if (!normalized.IsValid)
            {
                await WriteErrorAsync(ctx, 422, normalized.ErrorMessage, normalized.Errors, "invalid_response_error").ConfigureAwait(false);
                return;
            }
            output.Add(OpenAIResponsesFactory.OutputMessageItem(OpenAIResponsesFactory.NewMessageItemId(), knowledge.Normalize(normalized.NormalizedContent, structured: true), itemStatus));
        }
        else if (useParser || collector.IsParsed)
        {
            var parsed = collector.Resolve(_svc.Architecture, enableThinking, tools,
                FinishReasonMapper.IsTruncated(pipelineFinishReason));

            // The reasoning the parser separated goes first, as its own item (with thinking
            // off too, as Chat Completions returns a thinking-off reply's stray reasoning).
            if (!string.IsNullOrEmpty(parsed.Thinking))
                output.Add(OpenAIResponsesFactory.ReasoningItem(OpenAIResponsesFactory.NewReasoningItemId(), parsed.Thinking, itemStatus));

            if (!string.IsNullOrEmpty(parsed.Content))
                output.Add(OpenAIResponsesFactory.OutputMessageItem(OpenAIResponsesFactory.NewMessageItemId(), knowledge.Normalize(parsed.Content), itemStatus));

            if (parsed.ToolCalls != null)
                foreach (var call in parsed.ToolCalls)
                    output.Add(OpenAIResponsesFactory.FunctionCallItem(
                        OpenAIResponsesFactory.NewFunctionCallItemId(), OpenAIResponsesFactory.NewCallId(), call));
        }
        else
        {
            output.Add(OpenAIResponsesFactory.OutputMessageItem(OpenAIResponsesFactory.NewMessageItemId(), knowledge.Normalize(rawOutput), itemStatus));
        }

        var response = knowledge.WithSources(OpenAIResponsesFactory.Response(
            requestId, _svc.LoadedModelName, status, instructions, maxOutputTokens, output,
            store, samplingConfig, promptTokens, evalTokens, kvReusedTokens,
            incompleteReason: incompleteReason, reasoningTokens: reasoningTokens));

        string json = JsonSerializer.Serialize(response, JsonOptions.IgnoreNulls);
        if (store)
            _store.Store(new StoredResponse { Id = requestId, Json = json });

        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(json).ConfigureAwait(false);
    }

    // ---- Streaming ---------------------------------------------------------

    private async Task StreamResponseAsync(
        HttpContext ctx,
        string requestId,
        string modelName,
        string? instructions,
        int maxOutputTokens,
        List<ChatMessage> inferenceMessages,
        SamplingConfig samplingConfig,
        List<ToolFunction>? tools,
        bool enableThinking,
        StructuredOutputFormat? responseFormat,
        bool store,
        SkillRequestPlan? skillPlan,
        ILogger skillLogger,
        KnowledgeProtocolRequest knowledge,
        TextLoraAdapter? lora)
    {
        SseWriter.ApplyHeaders(ctx.Response);

        if (!HostedModelGuard.TryEnsureHostedModelLoaded(_svc, modelName,
                _options.StartupModelPath, _options.StartupMmProjPath, _options.DefaultBackend, out string loadError))
        {
            await SseWriter.WriteNamedEventAsync(ctx.Response, "response.failed",
                OpenAIResponsesFactory.Failed(requestId, modelName, loadError), ctx.RequestAborted).ConfigureAwait(false);
            return;
        }

        await SseWriter.WriteNamedEventAsync(ctx.Response, "response.created",
            OpenAIResponsesFactory.Created(requestId, _svc.LoadedModelName), ctx.RequestAborted).ConfigureAwait(false);

        bool bufferForStructured = responseFormat != null;
        bool useParser = !bufferForStructured &&
            (enableThinking || (tools != null && tools.Count > 0) || OutputParserFactory.IsAlwaysRequired(_svc.Architecture, _svc.ChatTemplate));

        IOutputParser? parser = null;
        string? generationSuffix = null;
        if (useParser)
        {
            parser = OutputParserFactory.Create(_svc.Architecture);
            parser.Init(enableThinking, tools);
            // Output deltas cannot be taken back (IOutputParser.StreamWithoutHolding).
            parser.StreamWithoutHolding();
        }

        var buffer = bufferForStructured ? new StringBuilder() : null;
        string? messageItemId = null;
        int messageIndex = -1;
        var messageText = new StringBuilder();
        // The open reasoning item: opened by a reasoning piece, closed by the next answer
        // piece (or the end), as OpenAI streams a reasoning item before the message it led
        // to. Reasoning after the answer has started (a later round of a tool loop) opens
        // another one at the next output_index.
        string? reasoningItemId = null;
        int reasoningIndex = -1;
        var reasoningText = new StringBuilder();
        // Items closed before the end, by output_index; the response lists every item so.
        var closedItems = new SortedList<int, object>();
        var toolCalls = new List<ToolCall>();
        int outputIndex = 0;
        int promptTokens = 0, evalTokens = 0, kvReusedTokens = 0, reasoningTokens = 0;
        string? pipelineFinishReason = null;
        // Set when the skills loop hands over already-separated pieces (see
        // SkillChatLoop). `parser` is bypassed for those, so it must not be flushed
        // at the end either.
        bool sawParsedUpdate = false;
        var knowledgeAnswer = knowledge.Enabled ? new StringBuilder() : null;

        async Task EmitDeltaAsync(string chunk, bool flushKnowledge = false)
        {
            if (string.IsNullOrEmpty(chunk))
                return;
            if (knowledgeAnswer != null && !flushKnowledge)
            {
                knowledgeAnswer.Append(chunk);
                return;
            }

            await CloseReasoningAsync().ConfigureAwait(false);
            if (messageItemId == null)
            {
                messageItemId = OpenAIResponsesFactory.NewMessageItemId();
                messageIndex = outputIndex++;
                await SseWriter.WriteNamedEventAsync(ctx.Response, "response.output_item.added",
                    OpenAIResponsesFactory.OutputItemAdded(messageIndex, OpenAIResponsesFactory.OutputMessageItem(messageItemId, "")), ctx.RequestAborted).ConfigureAwait(false);
                await SseWriter.WriteNamedEventAsync(ctx.Response, "response.content_part.added",
                    OpenAIResponsesFactory.ContentPartAdded(messageItemId, messageIndex, 0), ctx.RequestAborted).ConfigureAwait(false);
            }

            messageText.Append(chunk);
            await SseWriter.WriteNamedEventAsync(ctx.Response, "response.output_text.delta",
                OpenAIResponsesFactory.OutputTextDelta(messageItemId, messageIndex, 0, chunk), ctx.RequestAborted).ConfigureAwait(false);
        }

        // Reasoning streams as it is separated, as Chat Completions streams reasoning_content.
        async Task EmitReasoningAsync(string? chunk)
        {
            if (string.IsNullOrEmpty(chunk))
                return;
            if (reasoningItemId == null)
            {
                reasoningItemId = OpenAIResponsesFactory.NewReasoningItemId();
                reasoningIndex = outputIndex++;
                await SseWriter.WriteNamedEventAsync(ctx.Response, "response.output_item.added",
                    OpenAIResponsesFactory.OutputItemAdded(reasoningIndex,
                        OpenAIResponsesFactory.ReasoningItem(reasoningItemId, "", "in_progress")), ctx.RequestAborted).ConfigureAwait(false);
                await SseWriter.WriteNamedEventAsync(ctx.Response, "response.reasoning_summary_part.added",
                    OpenAIResponsesFactory.ReasoningSummaryPartAdded(reasoningItemId, reasoningIndex, 0), ctx.RequestAborted).ConfigureAwait(false);
            }

            reasoningText.Append(chunk);
            await SseWriter.WriteNamedEventAsync(ctx.Response, "response.reasoning_summary_text.delta",
                OpenAIResponsesFactory.ReasoningSummaryTextDelta(reasoningItemId, reasoningIndex, 0, chunk), ctx.RequestAborted).ConfigureAwait(false);
        }

        async Task CloseReasoningAsync(string status = "completed")
        {
            if (reasoningItemId == null)
                return;
            string text = reasoningText.ToString();
            await SseWriter.WriteNamedEventAsync(ctx.Response, "response.reasoning_summary_text.done",
                OpenAIResponsesFactory.ReasoningSummaryTextDone(reasoningItemId, reasoningIndex, 0, text), ctx.RequestAborted).ConfigureAwait(false);
            await SseWriter.WriteNamedEventAsync(ctx.Response, "response.reasoning_summary_part.done",
                OpenAIResponsesFactory.ReasoningSummaryPartDone(reasoningItemId, reasoningIndex, 0, text), ctx.RequestAborted).ConfigureAwait(false);
            object item = OpenAIResponsesFactory.ReasoningItem(reasoningItemId, text, status);
            await SseWriter.WriteNamedEventAsync(ctx.Response, "response.output_item.done",
                OpenAIResponsesFactory.OutputItemDone(reasoningIndex, item), ctx.RequestAborted).ConfigureAwait(false);
            closedItems.Add(reasoningIndex, item);
            reasoningItemId = null;
            reasoningText.Clear();
        }

        // The answer so far ends where another item begins (a function call the model has
        // started): text after that item opens a new message, as reasoning does.
        async Task CloseMessageAsync(string status = "completed")
        {
            if (messageItemId == null)
                return;
            string text = messageText.ToString();
            await SseWriter.WriteNamedEventAsync(ctx.Response, "response.output_text.done",
                OpenAIResponsesFactory.OutputTextDone(messageItemId, messageIndex, 0, text), ctx.RequestAborted).ConfigureAwait(false);
            await SseWriter.WriteNamedEventAsync(ctx.Response, "response.content_part.done",
                OpenAIResponsesFactory.ContentPartDone(messageItemId, messageIndex, 0, text), ctx.RequestAborted).ConfigureAwait(false);
            object item = OpenAIResponsesFactory.OutputMessageItem(messageItemId, text, status);
            await SseWriter.WriteNamedEventAsync(ctx.Response, "response.output_item.done",
                OpenAIResponsesFactory.OutputItemDone(messageIndex, item), ctx.RequestAborted).ConfigureAwait(false);
            closedItems.Add(messageIndex, item);
            messageItemId = null;
            messageText.Clear();
        }

        // A function call's item is added when the model has written the call's name and
        // completed, with its arguments as one delta, when the call is (StreamedToolCalls).
        var streamedCalls = new StreamedToolCalls(OpenAIResponsesFactory.NewCallId);
        string? callItemId = null;
        int callIndex = -1;

        async Task OpenCallAsync(StreamedToolCall opened)
        {
            await CloseReasoningAsync().ConfigureAwait(false);
            await CloseMessageAsync().ConfigureAwait(false);
            callItemId = OpenAIResponsesFactory.NewFunctionCallItemId();
            callIndex = outputIndex++;
            await SseWriter.WriteNamedEventAsync(ctx.Response, "response.output_item.added",
                OpenAIResponsesFactory.OutputItemAdded(callIndex,
                    OpenAIResponsesFactory.FunctionCallItem(callItemId, opened.Id, opened.Name, "", "in_progress")),
                ctx.RequestAborted).ConfigureAwait(false);
        }

        // The open call's end: its arguments, or (cut off, unreadable) an incomplete item
        // with none, which nothing can run.
        async Task CloseCallAsync(StreamedToolCall closed)
        {
            if (callItemId == null)
            {
                if (closed.Step == StreamedToolCallStep.Arguments)
                    toolCalls.Add(closed.Call!);
                return;
            }
            object item;
            if (closed.Step == StreamedToolCallStep.Arguments)
            {
                string arguments = OpenAIResponsesFactory.ArgumentsJson(closed.Call!);
                await SseWriter.WriteNamedEventAsync(ctx.Response, "response.function_call_arguments.delta",
                    OpenAIResponsesFactory.FunctionCallArgumentsDelta(callItemId, callIndex, arguments), ctx.RequestAborted).ConfigureAwait(false);
                await SseWriter.WriteNamedEventAsync(ctx.Response, "response.function_call_arguments.done",
                    OpenAIResponsesFactory.FunctionCallArgumentsDone(callItemId, callIndex, arguments), ctx.RequestAborted).ConfigureAwait(false);
                item = OpenAIResponsesFactory.FunctionCallItem(callItemId, closed.Id, closed.Call!);
            }
            else
                item = OpenAIResponsesFactory.FunctionCallItem(callItemId, closed.Id, closed.Name, "", "incomplete");
            await SseWriter.WriteNamedEventAsync(ctx.Response, "response.output_item.done",
                OpenAIResponsesFactory.OutputItemDone(callIndex, item), ctx.RequestAborted).ConfigureAwait(false);
            closedItems.Add(callIndex, item);
            callItemId = null;
        }

        async Task EmitParsedAsync(ParsedOutput parsed, bool truncated = false)
        {
            StreamedToolCalls.Steps callSteps = streamedCalls.Observe(parsed, truncated);
            if (callSteps.Closed is { } closedCall)
                await CloseCallAsync(closedCall).ConfigureAwait(false);
            foreach (StreamedToolCall whole in callSteps.Whole)
                toolCalls.Add(whole.Call!);
            await EmitReasoningAsync(parsed.Thinking).ConfigureAwait(false);
            await EmitDeltaAsync(parsed.Content).ConfigureAwait(false);
            if (callSteps.Opened is { } openedCall)
                await OpenCallAsync(openedCall).ConfigureAwait(false);
        }

        await foreach (var update
            in _svc.ChatStreamWithSkillsAsync(inferenceMessages, maxOutputTokens, ctx.RequestAborted, samplingConfig, tools, enableThinking, skillPlan, skillLogger, lora).ConfigureAwait(false))
        {
            knowledge.Observe(update);
            if (!update.Done)
            {
                // Text a parser holds sends nothing for as long as it is held.
                await SseWriter.KeepAliveIfIdleAsync(ctx.Response, KeepAliveInterval, ctx.RequestAborted).ConfigureAwait(false);
                if (update.RawGenerationSuffix != null)
                {
                    generationSuffix = update.RawGenerationSuffix;
                    parser?.SetGenerationPromptSuffix(generationSuffix);
                    if (string.IsNullOrEmpty(update.Piece)) continue;
                }
                if (update.IsParsed)
                {
                    // Pre-separated by the skills loop: the tool markup our parser
                    // would look for is already gone, and the reasoning arrives on its
                    // own field.
                    sawParsedUpdate = true;
                    if (update.ParsedToolCalls is { Count: > 0 })
                        toolCalls.AddRange(update.ParsedToolCalls);
                    if (bufferForStructured)
                        buffer!.Append(update.Piece);
                    else
                    {
                        await EmitReasoningAsync(update.ThinkingPiece).ConfigureAwait(false);
                        await EmitDeltaAsync(update.Piece).ConfigureAwait(false);
                    }
                    continue;
                }

                if (bufferForStructured)
                {
                    buffer!.Append(update.Piece);
                    continue;
                }

                if (parser != null)
                {
                    await EmitParsedAsync(parser.Add(update.Piece, false)).ConfigureAwait(false);
                    continue;
                }

                await EmitDeltaAsync(update.Piece).ConfigureAwait(false);
                continue;
            }

            promptTokens = update.PromptTokens;
            evalTokens = update.EvalTokens;
            kvReusedTokens = update.KvCacheReusedTokens;
            reasoningTokens = update.ReasoningTokens;
            pipelineFinishReason = update.FinishReason;
        }

        // Same status/incomplete_details mapping the non-streaming path uses, so
        // the response.completed frame's payload matches a buffered GET of the
        // same response id.
        var (status, incompleteReason) = FinishReasonMapper.ToResponsesStatus(pipelineFinishReason);
        string itemStatus = status == FinishReasonMapper.ResponsesIncomplete ? "incomplete" : "completed";

        var output = new List<object>();

        if (bufferForStructured)
        {
            string raw = buffer!.ToString();
            if (!sawParsedUpdate && generationSuffix != null)
            {
                var structuredParser = OutputParserFactory.Create(_svc.Architecture);
                structuredParser.Init(enableThinking, tools);
                structuredParser.SetGenerationPromptSuffix(generationSuffix);
                raw = structuredParser.Add(raw, true).Content;
            }
            var normalized = StructuredOutputValidator.NormalizeOutput(raw, responseFormat);
            if (!normalized.IsValid)
            {
                await SseWriter.WriteNamedEventAsync(ctx.Response, "response.failed",
                    OpenAIResponsesFactory.Failed(requestId, _svc.LoadedModelName, normalized.ErrorMessage), ctx.RequestAborted).ConfigureAwait(false);
                return;
            }

            await EmitDeltaAsync(normalized.NormalizedContent).ConfigureAwait(false);
        }
        else if (parser != null && !sawParsedUpdate)
        {
            await EmitParsedAsync(parser.Add("", true), FinishReasonMapper.IsTruncated(pipelineFinishReason)).ConfigureAwait(false);
            // A call still open at the end of the reply was cut off.
            if (streamedCalls.Finish() is { } cutOff)
                await CloseCallAsync(cutOff).ConfigureAwait(false);
        }

        if (knowledgeAnswer != null)
            await EmitDeltaAsync(knowledge.Normalize(knowledgeAnswer.ToString(), structured: responseFormat != null), flushKnowledge: true).ConfigureAwait(false);

        // Reasoning still open at the end was cut short with the response when it is incomplete.
        await CloseReasoningAsync(itemStatus).ConfigureAwait(false);

        await CloseMessageAsync(itemStatus).ConfigureAwait(false);
        output.AddRange(closedItems.Values);

        foreach (var call in toolCalls)
        {
            string fcItemId = OpenAIResponsesFactory.NewFunctionCallItemId();
            var fcItem = OpenAIResponsesFactory.FunctionCallItem(fcItemId, OpenAIResponsesFactory.NewCallId(), call);
            await SseWriter.WriteNamedEventAsync(ctx.Response, "response.output_item.added",
                OpenAIResponsesFactory.OutputItemAdded(outputIndex, fcItem), ctx.RequestAborted).ConfigureAwait(false);
            await SseWriter.WriteNamedEventAsync(ctx.Response, "response.output_item.done",
                OpenAIResponsesFactory.OutputItemDone(outputIndex, fcItem), ctx.RequestAborted).ConfigureAwait(false);
            output.Add(fcItem);
            outputIndex++;
        }

        var response = knowledge.WithSources(OpenAIResponsesFactory.Response(
            requestId, _svc.LoadedModelName, status, instructions, maxOutputTokens, output,
            store, samplingConfig, promptTokens, evalTokens, kvReusedTokens,
            incompleteReason: incompleteReason, reasoningTokens: reasoningTokens));

        if (store)
            _store.Store(new StoredResponse { Id = requestId, Json = JsonSerializer.Serialize(response, JsonOptions.IgnoreNulls) });

        await SseWriter.WriteNamedEventAsync(ctx.Response, "response.completed",
            OpenAIResponsesFactory.Completed(response), ctx.RequestAborted, JsonOptions.IgnoreNulls).ConfigureAwait(false);
    }

    // ---- Errors ------------------------------------------------------------

    private static Task WriteErrorAsync(HttpContext ctx, int statusCode, string? message, object? details = null, string type = "invalid_request_error")
    {
        ctx.Response.StatusCode = statusCode;
        return ctx.Response.WriteAsJsonAsync(new { error = new { message, type, details } }, JsonOptions.IgnoreNulls);
    }
}
