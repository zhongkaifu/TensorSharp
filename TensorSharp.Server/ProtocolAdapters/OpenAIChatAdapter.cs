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
/// Implements the OpenAI-compatible chat-completions surface
/// (<c>POST /v1/chat/completions</c> and <c>GET /v1/models</c>).
///
/// Structured-output and streaming both live here because the protocol's
/// quirks (<c>json_schema</c> needs a buffered/normalised stream, regular
/// streams emit per-token chunks plus a final <c>[DONE]</c> sentinel,
/// non-streaming returns a single <c>chat.completion</c>) are highly
/// interdependent and easier to follow when kept together.
/// </summary>
public sealed partial class OpenAIChatAdapter
{
    private readonly ModelService _svc;
    private readonly KnowledgeStore? _knowledge;
    private readonly ServerHostingOptions _options;
    private readonly UploadStoragePolicy _uploads;
    private readonly SkillRegistry _skills;
    private readonly ICodeRunner? _codeRunner;
    private readonly SessionWorkspaceManager _workspaces;
    private readonly ILoggerFactory _loggerFactory;

    /// <summary>How long a stream may go without a byte before it is sent a keep-alive
    /// (see <see cref="StreamKeepAlive"/>). Settable for tests.</summary>
    internal TimeSpan KeepAliveInterval { get; init; } = StreamKeepAlive.DefaultInterval;

    public OpenAIChatAdapter(
        ModelService svc,
        ServerHostingOptions options,
        UploadStoragePolicy uploads,
        SkillRegistry skills,
        ICodeRunner? codeRunner,
        SessionWorkspaceManager workspaces,
        ILoggerFactory loggerFactory)
        : this(svc, options, uploads, skills, codeRunner, workspaces, loggerFactory, null) { }

    public OpenAIChatAdapter(
        ModelService svc,
        ServerHostingOptions options,
        UploadStoragePolicy uploads,
        SkillRegistry skills,
        ICodeRunner? codeRunner,
        SessionWorkspaceManager workspaces,
        ILoggerFactory loggerFactory,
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
    }

    public IResult ListModels()
    {
        List<Dictionary<string, object>> data = string.IsNullOrWhiteSpace(_options.StartupModelPath)
            ? []
            : [new Dictionary<string, object>
            {
                ["id"] = Path.GetFileNameWithoutExtension(_options.StartupModelPath),
                ["object"] = "model",
                // OpenAI's Model object has it, and clients that decode strictly require it.
                ["created"] = AnthropicMessagesAdapter.ModelCreated(_options.StartupModelPath).ToUnixTimeSeconds(),
                ["owned_by"] = "local",
                ["loras"] = _svc.ListLoras()
                    .Select(l =>
                    {
                        var entry = new Dictionary<string, object>
                        {
                            ["id"] = l.Info.Name,
                            ["rank"] = l.Info.Rank,
                            ["alpha"] = l.Info.Alpha,
                            ["modules"] = l.Info.Modules,
                            // Whether the loaded model can apply it; a request naming one it
                            // cannot is a 400 with this reason.
                            ["applicable"] = l.Applicable,
                        };
                        if (!l.Applicable)
                            entry["reason"] = l.Reason ?? string.Empty;
                        return entry;
                    })
                    .ToList(),
            }];
        // A model that speaks (its speech decoder loaded) says so, with the chat modalities it serves and its voices; one that
        // hears can hold a live conversation, in text if it does not speak.
        string? realtime = _svc.IsAudioEncoderLoaded ? "/v1/realtime" : null;
        if (data.Count > 0 && _svc.SpeechOutputModel is { HasSpeechOutput: true } speaker)
        {
            data[0]["capabilities"] = realtime != null ? new[] { "chat", "audio_output", "realtime" } : new[] { "chat", "audio_output" };
            data[0]["audio"] = new
            {
                voices = speaker.SpeechVoices,
                sample_rate = speaker.SpeechSampleRate,
                modalities = new[] { new[] { "text" }, new[] { "text", "audio" }, new[] { "audio" } },
                formats = new[] { "wav", "pcm16" },
                speech_route = "/v1/audio/speech",
                realtime_route = realtime,
            };
        }
        else if (data.Count > 0 && realtime != null)
        {
            data[0]["capabilities"] = new[] { "chat", "realtime" };
            data[0]["audio"] = new { modalities = new[] { new[] { "text" } }, realtime_route = realtime };
        }
        return Results.Json(new { @object = "list", data });
    }

    /// <summary><c>GET /v1/models/{model}</c>: the hosted model (by file name or id), or OpenAI's 404.</summary>
    public IResult GetModel(string id)
    {
        if (string.IsNullOrWhiteSpace(_options.StartupModelPath)
            || !HostedModelGuard.MatchesHostedFileRequest(id, _options.StartupModelPath, allowBareModelId: true))
            return Results.Json(new
            {
                error = new
                {
                    message = $"The model '{id}' does not exist or is not hosted by this server.",
                    type = "invalid_request_error",
                    param = "model",
                    code = "model_not_found",
                },
            }, statusCode: 404);
        return Results.Json(new
        {
            id = Path.GetFileNameWithoutExtension(_options.StartupModelPath),
            @object = "model",
            created = AnthropicMessagesAdapter.ModelCreated(_options.StartupModelPath).ToUnixTimeSeconds(),
            owned_by = "local",
        });
    }

    public async Task ChatCompletionsAsync(HttpContext ctx)
    {
        var openaiLogger = _loggerFactory.CreateLogger("TensorSharp.Server.OpenAI.ChatCompletions");
        var body = await JsonSerializer.DeserializeAsync<JsonElement>(ctx.Request.Body).ConfigureAwait(false);

        if (!body.TryGetProperty("model", out var modelProp) || string.IsNullOrWhiteSpace(modelProp.GetString()))
        {
            openaiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                "/v1/chat/completions rejected: missing 'model'");
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new { error = new { message = "model is required", type = "invalid_request_error" } }).ConfigureAwait(false);
            return;
        }

        string? modelName = modelProp.GetString();

        if (!body.TryGetProperty("messages", out var messagesEl) || messagesEl.ValueKind != JsonValueKind.Array)
        {
            openaiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                "/v1/chat/completions rejected: missing 'messages' (model={Model})", modelName);
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new { error = new { message = "messages is required", type = "invalid_request_error" } }).ConfigureAwait(false);
            return;
        }

        bool stream = body.TryGetProperty("stream", out var streamProp) && streamProp.ValueKind == JsonValueKind.True;
        // llama.cpp's and Magnitude's switch for the generation's timings on the stream: TensorSharp sends them once, on
        // the final chunk. Absent or false leaves every chunk as it was.
        bool timingsPerToken = body.TryGetProperty("timings_per_token", out var timingsProp) && timingsProp.ValueKind == JsonValueKind.True;
        // Absent / null / non-positive falls back to the server's
        // --max-tokens (previously a hard-coded 200 that ignored the
        // operator's configuration entirely).
        int maxTokens = _options.ResolveMaxTokens(
            SamplingConfigParser.ReadRequestedMaxTokens(body, "max_tokens", "max_completion_tokens"));
        if (!SamplingConfigParser.TryValidateIgnoreEos(body, out string ignoreEosError))
        {
            openaiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                "/v1/chat/completions rejected: {Error} (model={Model})", ignoreEosError, modelName);
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new { error = new { message = ignoreEosError, type = "invalid_request_error" } }).ConfigureAwait(false);
            return;
        }
        var samplingConfig = SamplingConfigParser.ParseOpenAI(body, _options.SamplingDefaultsFor(_svc.Model));
        // A spoken reply (modalities with "audio"): settled before anything else is prepared.
        SpeechReplyRequest? speech = SpeechReplyRequest.Parse(body, stream, out string? speechError);
        speechError ??= speech?.Refusal(_svc.SpeechOutputModel, _svc.Architecture);
        if (speechError != null)
        {
            openaiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                "/v1/chat/completions rejected: {Error} (model={Model})", speechError, modelName);
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new { error = new { message = speechError, type = "invalid_request_error" } }).ConfigureAwait(false);
            return;
        }
        var knowledge = await KnowledgeProtocolRequest.ParseAsync(ctx, body, _knowledge, _svc.ContextTokens,
            reranker: _svc.CreateKnowledgeReranker()).ConfigureAwait(false);
        if (knowledge == null) return;
        List<ChatMessage> messages;
        try
        {
            // An assistant turn may be an earlier spoken reply sent back by its audio id: it is spliced back as generation
            // decoded it (its tokens, its frames' rows), or rendered as its transcript where that is not known.
            messages = ChatMessageParser.ParseOpenAI(messagesEl, _uploads, openaiLogger, _svc.Architecture,
                _svc.IsAudioEncoderLoaded, SpeechReplies.TranscriptOf,
                id => SpeechReplies.TryGet(id, out var e) ? e.Turn : null);
        }
        catch (UploadLimitExceededException ex)
        {
            openaiLogger.LogWarning(LogEventIds.UploadRejected,
                "/v1/chat/completions attachment rejected: {Reason}", ex.Message);
            ctx.Response.StatusCode = ex.StatusCode;
            await ctx.Response.WriteAsJsonAsync(new
            {
                error = new
                {
                    message = ex.Message,
                    // 413 (file over the cap) is the client's doing; 507 (quota) is server state.
                    type = ex.StatusCode == 413 ? "invalid_request_error" : "server_error",
                },
            }).ConfigureAwait(false);
            return;
        }
        catch (JsonException ex)
        {
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new { error = new { message = ex.Message, type = "invalid_request_error" } }).ConfigureAwait(false);
            return;
        }
        string requestId = OpenAIResponseFactory.NewRequestId();
        // gen_ai.response.id on the HTTP server span, so a client quoting the chatcmpl id
        // finds the trace. Set here, in this plain async method, from the request's own
        // activity feature: the chat span below lives in a pipeline that never sees the id.
        ServerSpan.SetResponseId(ctx, requestId);

        var openaiTools = ToolFunctionParser.ParseOpenAI(body);
        bool toolsDisabled = body.TryGetProperty("tool_choice", out var toolChoice) &&
            toolChoice.ValueKind == JsonValueKind.String && toolChoice.GetString() == "none";
        // Keep the parsed assistant/tool history, but do not offer any new
        // tools when the client requests a final answer. This also permits
        // a JSON response after a tool round with the original tool catalog.
        if (toolsDisabled)
            openaiTools = null;
        // `think`, or llama.cpp/vLLM's `chat_template_kwargs.enable_thinking` (see
        // ThinkingSwitchParser for why they must agree), else a named reasoning_effort.
        if (!ThinkingSwitchParser.TryParse(body, out bool openaiThink, out bool thinkFromReasoningEffort,
                out IReadOnlyList<string> ignoredKwargs, out string? thinkError))
        {
            openaiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                "/v1/chat/completions rejected: {Error} (id={ChatcmplId})", thinkError, requestId);
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new { error = new { message = thinkError, type = "invalid_request_error" } }).ConfigureAwait(false);
            return;
        }
        WarnIgnoredTemplateKwargsOnce(openaiLogger, ignoredKwargs);
        var requestedSkills = SkillSelectionParser.Parse(body);

        // A spoken reply runs what the text completion runs (tools, reasoning, skills, knowledge) and speaks its content;
        // a structured reply (JSON) is not something to say.
        if (speech != null)
        {
            string? conflict = body.TryGetProperty("response_format", out var rf) && rf.ValueKind != JsonValueKind.Null ? "response_format"
                : null;
            if (conflict != null)
            {
                string message = $"A spoken reply (modalities with \"audio\") is not combined with {conflict}: ask for modalities [\"text\"] for that.";
                openaiLogger.LogWarning(LogEventIds.HttpRequestRejected, "/v1/chat/completions rejected: {Error} (id={ChatcmplId})", message, requestId);
                ctx.Response.StatusCode = 400;
                await ctx.Response.WriteAsJsonAsync(new { error = new { message, type = "invalid_request_error" } }).ConfigureAwait(false);
                return;
            }
        }

        // A block-diffusion model has no tool-call loop: nothing could feed a result
        // back into a denoising turn, and it used to answer a "required" call with
        // prose and finish_reason=stop. Refuse the contract up front instead.
        bool toolChoiceRequested = !toolsDisabled && body.TryGetProperty("tool_choice", out var anyToolChoice)
            && anyToolChoice.ValueKind != JsonValueKind.Null;
        if (_svc.IsDiffusionModel && (openaiTools is { Count: > 0 } || toolChoiceRequested))
        {
            openaiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                "/v1/chat/completions rejected: tools/tool_choice on a diffusion model (id={ChatcmplId})", requestId);
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new
            {
                error = new
                {
                    message = "The loaded model generates by block diffusion and has no tool-call channel; " +
                              "remove tools and tool_choice from the request (only tool_choice \"none\" is accepted).",
                    type = "invalid_request_error",
                },
            }).ConfigureAwait(false);
            return;
        }

        if (!ReasoningEffortParser.TryParse(body, out string? reasoningEffort, out string? reasoningEffortError))
        {
            openaiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                "/v1/chat/completions rejected: {Error} (id={ChatcmplId})", reasoningEffortError, requestId);
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new { error = new { message = reasoningEffortError, type = "invalid_request_error" } }).ConfigureAwait(false);
            return;
        }
        samplingConfig.ReasoningEffort = reasoningEffort;

        string lastOpenAiUserContent = LoggingExtensions.SanitizeForLog(
            messages.LastOrDefault(m => m.Role == "user")?.Content ?? string.Empty, 512);
        if (openaiLogger.IsEnabled(LogLevel.Information))
            openaiLogger.LogInformation(LogEventIds.ChatStarted,
                "/v1/chat/completions request: id={ChatcmplId} model={Model} stream={Stream} maxTokens={MaxTokens} messages={Messages} tools={Tools} skills={Skills} thinking={Thinking} userInput=\"{LastUser}\"",
                requestId, modelName, stream, maxTokens, messages.Count, openaiTools?.Count ?? 0,
                requestedSkills?.Count ?? 0, openaiThink, LogContent.Of(lastOpenAiUserContent));

        if (requestedSkills is { Count: > 0 } && !_options.SkillsEnabled)
        {
            openaiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                "/v1/chat/completions rejected: skills requested but disabled (id={ChatcmplId})", requestId);
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new { error = new { message = "Agent skills are disabled on this server (--no-skills).", type = "invalid_request_error" } }).ConfigureAwait(false);
            return;
        }

        if (!OpenAIResponseFormatParser.TryParse(body, out StructuredOutputFormat? responseFormat, out string? responseFormatError))
        {
            openaiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                "/v1/chat/completions response_format invalid: {Error} (id={ChatcmplId})", responseFormatError, requestId);
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new { error = new { message = responseFormatError, type = "invalid_request_error" } }).ConfigureAwait(false);
            return;
        }

        // Thinking that only a reasoning_effort asked for gives way to response_format on a
        // family whose reasoning cannot come before the JSON grammar: the request was valid
        // (and answered) before reasoning_effort turned thinking on, so it is not refused now.
        if (responseFormat != null && thinkFromReasoningEffort && !HasDelayedThinkingGrammar(_svc.Architecture))
        {
            openaiThink = false;
            WarnEffortYieldsToResponseFormatOnce(openaiLogger, _svc.Architecture);
        }

        // The compatibility check sees the CLIENT's tools, never the built-in skill
        // tools added below: a request that combines response_format with skills is
        // legal (skills are delivered inline for it, see SkillRequestPlan.Create),
        // while active client tool generation remains incompatible with it.
        if (responseFormat != null && !await ValidateStructuredOutputCompatibilityAsync(
                ctx, responseFormat, openaiThink, openaiTools, _svc.Architecture).ConfigureAwait(false))
            return;

        // An API request gets this host's own tools (skills, the shell, sub-agents, MCP servers) only when
        // it asks for them, with or without tools of its own (SkillRequestPlan.Create's hostToolsOnRequestOnly).
        bool? requestedDiscovery = SkillSelectionParser.ParseDiscovery(body);
        using RequestWorkspaceLease? workspaceLease = RequestWorkspaceLease.Acquire(
            _workspaces, _codeRunner, _svc.Architecture, allowTools: responseFormat == null && !toolsDisabled
                && SkillRequestPlan.ClientRequestsSkills(requestedSkills, requestedDiscovery));

        var skillPlan = SkillRequestPlan.Create(
            _skills, requestedSkills, requestedDiscovery, openaiTools,
            _svc.Architecture, _svc.ContextTokens, _options, out var unknownSkills,
            allowTools: responseFormat == null && !toolsDisabled, codeRunner: _codeRunner,
            workspace: workspaceLease?.Workspace, logger: openaiLogger,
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
            openaiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                "/v1/chat/completions rejected: unknown skills {Unknown} (id={ChatcmplId})",
                string.Join(",", unknownSkills), requestId);
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new
            {
                error = new
                {
                    message = $"No skill called '{unknownSkills[0]}' is installed. "
                              + "GET /v1/skills lists what this server has.",
                    type = "invalid_request_error",
                },
            }).ConfigureAwait(false);
            return;
        }

        var effectiveTools = skillPlan?.Tools ?? openaiTools;
        TensorSharp.Runtime.Grammar.IToolCallGrammar? toolGrammar = null;
        try
        {
            ValidateClientToolChoice(body, openaiTools);
            if (IsDeepSeek41(_svc.Architecture))
                toolGrammar = PrepareDeepSeek41ToolGrammar(body, openaiTools, effectiveTools, responseFormat);
            else if (IsMiniMaxM3(_svc.Architecture))
                toolGrammar = PrepareMiniMaxM3ToolGrammar(body, openaiTools, responseFormat);
            else if (TensorSharp.Runtime.Grammar.QwenXmlToolGrammar.AppliesTo(_svc.Architecture, _svc.ChatTemplate))
                toolGrammar = PrepareQwenXmlToolGrammar(body, openaiTools, responseFormat);
        }
        catch (Exception ex) when (ex is NotSupportedException or JsonException or ArgumentException)
        {
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new { error = new { message = ex.Message, type = "invalid_request_error" } }).ConfigureAwait(false);
            return;
        }
        var inferenceMessages = StructuredOutputPrompt.Apply(messages, responseFormat);
        if (skillPlan != null)
        {
            inferenceMessages = skillPlan.Apply(inferenceMessages);
            if (openaiLogger.IsEnabled(LogLevel.Information))
                openaiLogger.LogInformation(LogEventIds.SkillSelected,
                    "/v1/chat/completions skills: id={ChatcmplId} selected={Selected} announced={Announced} inlined={Inlined} catalog={Catalog} tools={ToolsOffered} promptTokens~{PromptTokens}",
                    requestId, skillPlan.DescribeSelection(), skillPlan.Prompt.Deferred.Count,
                    skillPlan.Prompt.Inlined.Count,
                    skillPlan.Prompt.Catalog.Count, skillPlan.ToolsOffered, skillPlan.Prompt.ApproximateTokens);
        }

        // LoRA: an explicit `lora` field names a loaded adapter (null, "none" or empty = the
        // base model, as when it is omitted). It is resolved once, here, before any output,
        // and travels with this request alone; a request that cannot run with it gets a 400,
        // never a reply from the base model or from part of the adapter.
        TextLoraAdapter? lora = null;
        if (body.TryGetProperty("lora", out var loraProp) && loraProp.ValueKind != JsonValueKind.Null)
        {
            if (loraProp.ValueKind != JsonValueKind.String)
            {
                openaiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                    "/v1/chat/completions rejected: 'lora' must be a string (id={ChatcmplId})", requestId);
                ctx.Response.StatusCode = 400;
                await ctx.Response.WriteAsJsonAsync(new
                {
                    error = new
                    {
                        message = "lora must be a string naming a loaded adapter, or \"none\"",
                        type = "invalid_request_error",
                        param = "lora",
                    },
                }).ConfigureAwait(false);
                return;
            }

            if (!_svc.TryResolveLoraRequest(loraProp.GetString(), out lora, out LoraRequestError? loraError))
            {
                openaiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                    "/v1/chat/completions rejected: {LoraError} (id={ChatcmplId})", loraError!.Message, requestId);
                ctx.Response.StatusCode = 400;
                await ctx.Response.WriteAsJsonAsync(new { error = loraError.ToOpenAIError() }).ConfigureAwait(false);
                return;
            }
            if (lora != null)
                openaiLogger.LogInformation(LogEventIds.ChatStarted,
                    "/v1/chat/completions lora: id={ChatcmplId} adapter={Adapter}", requestId, lora.Id);
        }

        if (speech != null && SpeaksInItsReply(speech, messages, openaiThink, effectiveTools, skillPlan, knowledge.Enabled))
        {
            // A plain English reply: the client's messages as they are, on the engine as one driven request of text and speech.
            await SpeechCompletionAsync(ctx, requestId, modelName!, messages, maxTokens, samplingConfig, speech, stream, lora, openaiLogger)
                .ConfigureAwait(false);
            return;
        }

        // (Not beside the prompt of skills that the request asks for: a model with a prompt of its own calls no tool under it.)
        List<ChatMessage> sent = inferenceMessages;
        if (speech != null) inferenceMessages = ChatGenerationPipeline.AsSpokenConversation(sent, _svc.SpeechOutputModel, speech.Language);
        inferenceMessages = await knowledge.PrepareAsync(ctx, inferenceMessages, skillPlan?.ToolsOffered == true,
            completeDocumentFits: candidate => _svc.KnowledgePromptFits(candidate, maxTokens, effectiveTools, openaiThink)).ConfigureAwait(false);
        if (inferenceMessages == null) return;
        if (speech != null)
            inferenceMessages = await ChatGenerationPipeline.WithLanguageNoteAsync(inferenceMessages, sent, _svc.SpeechOutputModel, speech.Language,
                _svc.LanguageOfSpeechAsync, openaiLogger, ctx.RequestAborted).ConfigureAwait(false);

        // Every other spoken reply is this text completion with its content spoken as it is written.
        using SpokenCompletion? spoken = speech == null ? null : new SpokenCompletion(this, ctx, requestId, speech, messages, stream);
        if (stream)
        {
            await StreamCompletionAsync(ctx, requestId, modelName!, inferenceMessages, maxTokens,
                samplingConfig, effectiveTools, openaiThink, responseFormat, skillPlan, openaiLogger, toolGrammar, knowledge, lora,
                spoken, timingsPerToken).ConfigureAwait(false);
        }
        else
        {
            await CompleteSyncAsync(ctx, requestId, modelName!, inferenceMessages, maxTokens,
                samplingConfig, effectiveTools, openaiThink, responseFormat, skillPlan, openaiLogger, toolGrammar, knowledge, lora,
                spoken).ConfigureAwait(false);
        }
    }

    // ---- Validation ------------------------------------------------------

    private static readonly HashSet<string> s_ignoredKwargsReported = new(StringComparer.Ordinal);

    /// <summary>
    /// Say once per key that a <c>chat_template_kwargs</c> entry other than
    /// <c>enable_thinking</c> has no effect here, instead of dropping it in silence.
    /// pi sends <c>preserve_thinking</c> with every request in its
    /// <c>qwen-chat-template</c> mode, so this is once per process, not per request.
    /// </summary>
    private static void WarnIgnoredTemplateKwargsOnce(ILogger logger, IReadOnlyList<string> keys)
    {
        foreach (string key in keys)
        {
            lock (s_ignoredKwargsReported)
            {
                if (!s_ignoredKwargsReported.Add(key)) continue;
            }
            logger.LogWarning(LogEventIds.RequestContentDropped,
                "/v1/chat/completions: chat_template_kwargs.{Key} is ignored; only enable_thinking is read " +
                "(the same switch as think). The prompt renders as if the key were absent. Reported once per key.",
                key);
        }
    }

    private static int s_effortYieldsToResponseFormatReported;

    /// <summary>
    /// Say once that a reasoning_effort did not turn thinking on because response_format
    /// needs the JSON grammar from the first token on this family, instead of dropping the
    /// reasoning in silence. <c>"think": true</c> with response_format is still HTTP 400 here.
    /// </summary>
    private static void WarnEffortYieldsToResponseFormatOnce(ILogger logger, string architecture)
    {
        if (Interlocked.Exchange(ref s_effortYieldsToResponseFormatReported, 1) != 0)
            return;
        logger.LogWarning(LogEventIds.RequestContentDropped,
            "/v1/chat/completions: reasoning_effort with response_format runs with thinking off on {Architecture}: " +
            "its JSON grammar applies from the first token, so the reply has no reasoning. Reported once.",
            architecture);
    }

    /// <summary>True when the family declares where reasoning ends, so a JSON grammar can wait for it.</summary>
    private static bool HasDelayedThinkingGrammar(string architecture)
        => !string.IsNullOrEmpty(ChatProtocolRegistry.For(architecture)?.ThinkingGrammarActivationTrigger);

    private static async Task<bool> ValidateStructuredOutputCompatibilityAsync(
        HttpContext ctx,
        StructuredOutputFormat responseFormat,
        bool openaiThink,
        List<ToolFunction>? openaiTools,
        string architecture)
    {
        bool delayedThinkingGrammar = HasDelayedThinkingGrammar(architecture);
        if (openaiThink && !delayedThinkingGrammar)
        {
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new { error = new { message = "response_format cannot be combined with think=true", type = "invalid_request_error" } }).ConfigureAwait(false);
            return false;
        }

        if (openaiTools != null && openaiTools.Count > 0)
        {
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new { error = new { message = "response_format cannot be combined with tools", type = "invalid_request_error" } }).ConfigureAwait(false);
            return false;
        }

        var schemaValidation = StructuredOutputValidator.ValidateSchema(responseFormat);
        if (!schemaValidation.IsValid)
        {
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(new
            {
                error = new
                {
                    message = schemaValidation.ErrorMessage,
                    type = "invalid_request_error",
                    details = schemaValidation.Errors,
                },
            }).ConfigureAwait(false);
            return false;
        }

        return true;
    }

    // Structured output (response_format json_object / json_schema) must
    // produce a JSON object, so constrain the FIRST sampled token to a
    // '{'-opening candidate — the same effect llama.cpp gets from its JSON
    // grammar. Without it, chatty models ramble prose before the object;
    // the streaming filter suppresses that preamble, so clients saw
    // seconds of dead air before the first byte (TTFT looked like decode,
    // not prefill), and the buffered/normalized paths threw the preamble
    // away anyway. The grammar supersedes it; it applies when no grammar can
    // be built for the requested format.
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<object, int[]>
        s_jsonOpenerTokens = [];
    private static readonly string[] s_createValueCallback = ["{", " {", "{\"", "{\n"];

    /// <summary>
    /// Attach a grammar constraint for the requested structured-output
    /// format, so the decoder can only emit tokens that keep the response
    /// structurally valid.
    /// </summary>
    /// <remarks>
    /// This replaces prompt-and-hope. Previously JSON mode asked the model
    /// nicely and repaired the result afterwards, which cannot guarantee
    /// anything — a truncated or malformed object still reached the client,
    /// and a tool call built on it failed. With a grammar the invalid tokens
    /// are simply not available to sample.
    /// <para>
    /// Falls back to the first-token constraint if a grammar cannot be built
    /// (an exotic schema, say), or for a reply that does not begin with the
    /// document (thinking is on, say) to the check of the complete reply: a
    /// request that degrades to that is far better than one that 500s.
    /// </para>
    /// </remarks>
    private SamplingConfig? WithStructuredOutputConstraint(
        SamplingConfig? samplingConfig, StructuredOutputFormat? responseFormat, bool enableThinking)
    {
        if (responseFormat == null || samplingConfig == null)
            return samplingConfig;
        var tok = _svc.Model?.Tokenizer;
        if (tok == null)
        {
            _loggerFactory.CreateLogger("TensorSharp.Server.OpenAI.StructuredOutput")
                .LogWarning(
                    "response_format {Kind} was requested but the loaded model exposes no tokenizer, so the " +
                    "constraint is dropped: generating WITHOUT the JSON constraint, and the response may not " +
                    "be valid JSON.", responseFormat.Kind);
            return samplingConfig;
        }

        try
        {
            var cache = responseFormat.Kind == StructuredOutputKind.JsonSchema
                ? TensorSharp.Runtime.Grammar.GrammarLibrary.ForJsonSchema(responseFormat.SchemaJson, tok)
                : TensorSharp.Runtime.Grammar.GrammarLibrary.ForJsonObject(tok);

            var withGrammar = samplingConfig.Clone();
            // One constraint per request: it holds the live parse
            // position, so sharing it across sequences would let them
            // advance each other's parser.
            var constraint =
                TensorSharp.Runtime.Grammar.GrammarLibrary.NewConstraint(cache, tok);
            // A model that reasons before it answers must be allowed to
            // do so: enforcing the schema from token 0 forbids its own
            // channel header and it answers the shape instead of the
            // question (see OutputParserFactory.GrammarActivationTrigger).
            string? trigger = OutputParserFactory.GrammarActivationTrigger(_svc.Architecture, enableThinking);
            if (trigger != null)
                constraint.ActivateAfter(trigger, skipLeadingWhitespace: true);
            withGrammar.Grammar = constraint;
            return withGrammar;
        }
        catch (Exception ex)
        {
            // A reply that reasons first has no first token to hold to the document. It is checked at its end, as every such reply is.
            // (Some models write a header before every reply, with thinking off too.)
            bool reasonsFirst = OutputParserFactory.GrammarActivationTrigger(_svc.Architecture, enableThinking) != null;
            _loggerFactory.CreateLogger("TensorSharp.Server.OpenAI.StructuredOutput")
                .LogWarning(ex, "Could not build a grammar for {Kind}; falling back to {Fallback}.", responseFormat.Kind,
                    reasonsFirst ? "the check of the complete reply" : "the first-token constraint");
            if (reasonsFirst) return samplingConfig;
        }

        return WithJsonFirstTokenConstraint(samplingConfig, responseFormat);
    }

    private SamplingConfig? WithJsonFirstTokenConstraint(
        SamplingConfig samplingConfig, StructuredOutputFormat responseFormat)
    {
        if (responseFormat == null || samplingConfig == null)
            return samplingConfig;
        var tokenizer = _svc.Model?.Tokenizer;
        if (tokenizer == null)
            return samplingConfig;

        int[] openers = s_jsonOpenerTokens.GetValue(tokenizer, tk =>
        {
            var t = (TensorSharp.Runtime.ITokenizer)tk;
            var ids = new HashSet<int>();
            // Common object-opening spellings; the sampler picks the most
            // probable, so the model still chooses its preferred one.
            foreach (string opener in s_createValueCallback)
            {
                try
                {
                    var enc = t.Encode(opener, addSpecial: false);
                    if (enc != null && enc.Count > 0)
                        ids.Add(enc[0]);
                }
                catch
                {
                    // A tokenizer that can't encode a literal is fine — just
                    // skip that spelling.
                }
            }
            return ids.Count > 0 ? System.Linq.Enumerable.ToArray(ids) : [];
        });
        if (openers.Length == 0)
            return samplingConfig;

        var constrained = samplingConfig.Clone();
        constrained.FirstTokenAllowList = openers;
        return constrained;
    }

    // ---- Streaming -------------------------------------------------------

    private async Task StreamCompletionAsync(
        HttpContext ctx,
        string requestId,
        string modelName,
        List<ChatMessage> inferenceMessages,
        int maxTokens,
        SamplingConfig? samplingConfig,
        List<ToolFunction>? openaiTools,
        bool openaiThink,
        StructuredOutputFormat? responseFormat,
        SkillRequestPlan? skillPlan,
        ILogger skillLogger,
        TensorSharp.Runtime.Grammar.IToolCallGrammar? toolGrammar,
        KnowledgeProtocolRequest knowledge,
        TextLoraAdapter? lora,
        SpokenCompletion? spoken = null,
        bool timingsPerToken = false)
    {
        // Structured replies stream as they are generated, like any other (this is what
        // OpenAI does too), so their first token arrives when the prompt is done. Only a
        // json_schema reply that nothing shapes from its first token is collected and
        // checked before anything is sent (StreamsSchemaReply), which is known once the
        // constraint is made: until then no header is sent for it.
        bool strict = responseFormat?.Kind == StructuredOutputKind.JsonSchema;
        if (!strict)
            SseWriter.ApplyHeaders(ctx.Response);

        if (!HostedModelGuard.TryEnsureHostedModelLoaded(_svc, modelName,
                _options.StartupModelPath, _options.StartupMmProjPath, _options.DefaultBackend, out string loadError))
        {
            if (strict)
            {
                ctx.Response.StatusCode = 404;
                await ctx.Response.WriteAsJsonAsync(new { error = new { message = loadError, type = "invalid_request_error" } }).ConfigureAwait(false);
            }
            else
            {
                await SseWriter.WriteEventAsync(ctx.Response,
                    OpenAIResponseFactory.ErrorContentChunk(requestId, modelName, loadError),
                    ctx.RequestAborted).ConfigureAwait(false);
                await SseWriter.WriteDoneSentinelAsync(ctx.Response, ctx.RequestAborted).ConfigureAwait(false);
            }
            return;
        }

        samplingConfig = WithStructuredOutputConstraint(samplingConfig, responseFormat, openaiThink);
        samplingConfig = WithToolCallGrammar(samplingConfig, toolGrammar, openaiThink);
        bool bufferForStructured = strict && !StreamsSchemaReply(responseFormat!, samplingConfig, knowledge);
        if (strict && !bufferForStructured)
            SseWriter.ApplyHeaders(ctx.Response);

        // With the constraint in place and before it has seen a token: a reply it shapes
        // from token 0 needs no parser for stray reasoning, and the pipeline primes none.
        bool useStreamParser = openaiThink || (openaiTools != null && openaiTools.Count > 0)
            || OutputParserFactory.IsAlwaysRequired(_svc.Architecture, _svc.ChatTemplate, samplingConfig);
        var buffer = bufferForStructured ? new StringBuilder() : null;
        // What was sent of a json_schema reply that streams, to be held against its schema at the end.
        var sentDocument = strict && !bufferForStructured ? new StringBuilder() : null;
        var knowledgeAnswer = knowledge.Enabled ? new StringBuilder() : null;
        Task EmitContentAsync(string content)
        {
            sentDocument?.Append(content);
            if (knowledgeAnswer != null) { knowledgeAnswer.Append(content); return Task.CompletedTask; }
            // A spoken reply's content is its transcript, spoken as it streams.
            if (spoken != null) return spoken.SayAsync(content);
            return SseWriter.WriteEventAsync(ctx.Response,
                OpenAIResponseFactory.ContentChunk(requestId, _svc.LoadedModelName, content), ctx.RequestAborted);
        }
        if (spoken != null) await spoken.StartAsync().ConfigureAwait(false);

        IOutputParser? parser = null;
        bool sawToolCall = false;
        // A call's name is written when the model has written it, its arguments when the
        // call is complete (StreamedToolCalls).
        var streamedCalls = new StreamedToolCalls(OpenAIResponseFactory.NewToolCallId);
        // Set once the skills loop hands over pre-parsed pieces, so the structured
        // flush below does not run a parser over text that has already been through
        // one.
        bool preParsed = false;
        if (useStreamParser && !bufferForStructured)
        {
            parser = OutputParserFactory.Create(_svc.Architecture);
            parser.Init(openaiThink, openaiTools);
            // Deltas cannot be taken back: a family that streams a possibly-reasoning reply as generated does so here.
            parser.StreamWithoutHolding();
        }

        // A structured reply that streams: strip code fences / leading prose / stray
        // tags and keep only the balanced JSON object, matching the clean shape the
        // buffered and non-streaming paths emit.
        var jsonObjectFilter = responseFormat != null && !bufferForStructured
            ? new StreamingJsonObjectFilter() : null;

        // Pulled by hand: a spoken reply streams its speech while the next update is on its way (a tool's run).
        await using IAsyncEnumerator<ChatStreamUpdate> updates = _svc.ChatStreamWithSkillsAsync(inferenceMessages, maxTokens,
            ctx.RequestAborted, samplingConfig, openaiTools, openaiThink, skillPlan, skillLogger, lora).GetAsyncEnumerator(ctx.RequestAborted);
        while (spoken != null ? await spoken.NextAsync(updates).ConfigureAwait(false) : await updates.MoveNextAsync().ConfigureAwait(false))
        {
            ChatStreamUpdate update = updates.Current;
            knowledge.Observe(update);
            string piece = update.Piece;
            if (!update.Done)
            {
                if (update.ToolProgressPhase != null || update.ParsedToolCalls is { Count: > 0 })
                    spoken?.EndOfRound();
                // Text a parser holds sends nothing for as long as it is held.
                await SseWriter.KeepAliveIfIdleAsync(ctx.Response, KeepAliveInterval, ctx.RequestAborted).ConfigureAwait(false);
                if (update.RawGenerationSuffix != null)
                {
                    parser?.SetGenerationPromptSuffix(update.RawGenerationSuffix);
                    if (string.IsNullOrEmpty(piece)) continue;
                }
                if (update.IsParsed)
                {
                    // Pre-separated by the skills loop (see SkillChatLoop): content,
                    // reasoning and tool calls arrive on their own fields, and the
                    // tool markup that our parser would look for is already gone.
                    preParsed = true;
                    if (bufferForStructured)
                    {
                        buffer!.Append(piece);
                        continue;
                    }
                    if (update.ParsedToolCalls is { Count: > 0 })
                    {
                        sawToolCall = true;
                        await SseWriter.WriteEventAsync(ctx.Response,
                            OpenAIResponseFactory.ToolCallsChunk(requestId, _svc.LoadedModelName, update.ParsedToolCalls),
                            ctx.RequestAborted).ConfigureAwait(false);
                    }
                    if (!string.IsNullOrEmpty(update.ThinkingPiece))
                        await SseWriter.WriteEventAsync(ctx.Response,
                            OpenAIResponseFactory.ReasoningContentChunk(requestId, _svc.LoadedModelName, update.ThinkingPiece),
                            ctx.RequestAborted).ConfigureAwait(false);
                    if (!string.IsNullOrEmpty(piece))
                    {
                        string parsedContent = jsonObjectFilter != null ? jsonObjectFilter.Feed(piece) : piece;
                        if (!string.IsNullOrEmpty(parsedContent))
                            await EmitContentAsync(parsedContent).ConfigureAwait(false);
                    }
                    continue;
                }

                if (bufferForStructured)
                {
                    buffer!.Append(piece);
                    continue;
                }

                if (parser != null)
                {
                    var parsed = parser.Add(piece, false);
                    StreamedToolCalls.Steps callSteps = streamedCalls.Observe(parsed);
                    if (callSteps.CompletedAny)
                    {
                        sawToolCall = true;
                        spoken?.EndOfRound();
                        await SseWriter.WriteEventAsync(ctx.Response,
                            OpenAIResponseFactory.ToolCallDeltasChunk(requestId, _svc.LoadedModelName, CompletedCalls(callSteps)),
                            ctx.RequestAborted).ConfigureAwait(false);
                    }
                    // Stream the model's reasoning ("analysis"/thinking channel)
                    // as incremental reasoning_content deltas so the first token
                    // reaches the client right after prefill. Previously this was
                    // parsed then dropped (a null-content chunk), which buffered
                    // the whole reasoning block and inflated TTFT to the full
                    // reasoning-decode time for reasoning-first models (gpt-oss).
                    if (!string.IsNullOrEmpty(parsed.Thinking))
                    {
                        await SseWriter.WriteEventAsync(ctx.Response,
                            OpenAIResponseFactory.ReasoningContentChunk(requestId, _svc.LoadedModelName, parsed.Thinking),
                            ctx.RequestAborted).ConfigureAwait(false);
                    }
                    string emitContent = parsed.Content ?? "";
                    if (emitContent.Length > 0)
                    {
                        string chunkContent = jsonObjectFilter != null ? jsonObjectFilter.Feed(emitContent) : emitContent;
                        if (chunkContent.Length > 0)
                            await EmitContentAsync(chunkContent).ConfigureAwait(false);
                    }
                    // The call the model has begun: its name now, its arguments when it is complete.
                    if (callSteps.Opened is { } opened)
                        await SseWriter.WriteEventAsync(ctx.Response,
                            OpenAIResponseFactory.ToolCallDeltasChunk(requestId, _svc.LoadedModelName, new[] { opened }),
                            ctx.RequestAborted).ConfigureAwait(false);
                    continue;
                }

                string passthrough = piece;
                if (jsonObjectFilter != null)
                {
                    passthrough = jsonObjectFilter.Feed(piece);
                    if (passthrough.Length == 0)
                        continue;
                }
                await EmitContentAsync(passthrough).ConfigureAwait(false);
                continue;
            }

            if (bufferForStructured)
            {
                if (!await FlushStructuredCompletionAsync(ctx, requestId, responseFormat,
                        buffer!.ToString(), useStreamParser && !preParsed, openaiThink, openaiTools, update, knowledge,
                        timingsPerToken).ConfigureAwait(false))
                    return;
                continue;
            }

            if (parser != null && !preParsed)
            {
                ParsedOutput finalParsed = FinishReasonMapper.EndReply(parser, update.FinishReason);
                // A call the reply was cut off in gets no arguments, and the finish reason
                // below is not "tool_calls" on its account.
                StreamedToolCalls.Steps finalSteps = streamedCalls.Observe(finalParsed);
                if (finalSteps.CompletedAny)
                {
                    sawToolCall = true;
                    await SseWriter.WriteEventAsync(ctx.Response,
                        OpenAIResponseFactory.ToolCallDeltasChunk(requestId, _svc.LoadedModelName, CompletedCalls(finalSteps)),
                        ctx.RequestAborted).ConfigureAwait(false);
                }

                if (!string.IsNullOrEmpty(finalParsed.Thinking))
                    await SseWriter.WriteEventAsync(ctx.Response,
                        OpenAIResponseFactory.ReasoningContentChunk(requestId, _svc.LoadedModelName, finalParsed.Thinking),
                        ctx.RequestAborted).ConfigureAwait(false);

                if (!string.IsNullOrEmpty(finalParsed.Content))
                {
                    string finalContent = jsonObjectFilter != null
                        ? jsonObjectFilter.Feed(finalParsed.Content)
                        : finalParsed.Content;
                    if (!string.IsNullOrEmpty(finalContent))
                        await EmitContentAsync(finalContent).ConfigureAwait(false);
                }
            }
            if (sentDocument != null && !FinishReasonMapper.IsTruncated(update.FinishReason)
                && !await EndsAsItsSchemaAsync(ctx, responseFormat!, sentDocument.ToString()).ConfigureAwait(false))
                return;
            if (knowledgeAnswer != null && knowledgeAnswer.Length > 0)
            {
                string answer = knowledge.Normalize(knowledgeAnswer.ToString(), structured: responseFormat != null);
                if (spoken != null)
                    await spoken.SayAsync(answer).ConfigureAwait(false);
                else
                    await SseWriter.WriteEventAsync(ctx.Response,
                        OpenAIResponseFactory.ContentChunk(requestId, _svc.LoadedModelName, answer),
                        ctx.RequestAborted).ConfigureAwait(false);
            }
            if (spoken != null)
            {
                SpeechReplyStore.Entry entry = await spoken.FinishAsync(skillLogger).ConfigureAwait(false);
                await SseWriter.WriteEventAsync(ctx.Response, AudioChunk(requestId, new { expires_at = entry.ExpiresAt.ToUnixTimeSeconds() }),
                    ctx.RequestAborted).ConfigureAwait(false);
            }
            await SseWriter.WriteEventAsync(ctx.Response,
                OpenAIResponseFactory.WithTimings(knowledge.WithSources(OpenAIResponseFactory.EndChunk(requestId, _svc.LoadedModelName,
                    FinishReasonMapper.ToOpenAIChat(update.FinishReason, sawToolCall),
                    update.PromptTokens, update.EvalTokens, update.KvCacheReusedTokens)),
                    timingsPerToken ? update.Timings : null),
                ctx.RequestAborted).ConfigureAwait(false);

            await SseWriter.WriteDoneSentinelAsync(ctx.Response, ctx.RequestAborted).ConfigureAwait(false);
            await ctx.Response.Body.FlushAsync(ctx.RequestAborted).ConfigureAwait(false);
        }
    }

    /// <summary>The calls a parser result completed, in order: the arguments of the one that was open, then whole calls.</summary>
    private static List<StreamedToolCall> CompletedCalls(StreamedToolCalls.Steps steps)
    {
        var completed = new List<StreamedToolCall>(steps.Whole.Count + 1);
        if (steps.Closed is { Step: StreamedToolCallStep.Arguments } arguments)
            completed.Add(arguments);
        completed.AddRange(steps.Whole);
        return completed;
    }

    /// <summary>A whole spoken reply's content spoken (after the text is complete): its <c>message.audio</c>, or null when
    /// it has no content.</summary>
    private static async Task<object?> SpeakWholeAsync(SpokenCompletion spoken, string content, ILogger logger)
    {
        await spoken.SayAsync(content).ConfigureAwait(false);
        SpeechReplyStore.Entry entry = await spoken.FinishAsync(logger).ConfigureAwait(false);
        return spoken.WholeAudio(entry);
    }

    /// <summary>
    /// Whether a <c>json_schema</c> reply can be sent as it is generated: its grammar applies from the first token, so every
    /// piece already belongs to a document of the schema and the end has nothing to correct (<c>max_tokens</c> can still cut
    /// it short, which the finish reason says; for what no grammar holds a document to, see
    /// <see cref="EndsAsItsSchemaAsync"/>). The others are collected, checked, normalized and sent at once: where the
    /// grammar waits for the end of the reasoning, which a model may never write; where none could be built; from a
    /// block-diffusion model, which does not sample token by token; an answer that is held for its sources anyway; where a stop
    /// string may cut the document, which its finish reason would not say; and where the schema also allows something else than
    /// an object, of which a stream (<see cref="StreamingJsonObjectFilter"/>) sends nothing.
    /// </summary>
    private bool StreamsSchemaReply(StructuredOutputFormat format, SamplingConfig? samplingConfig, KnowledgeProtocolRequest knowledge)
        => samplingConfig?.Grammar?.IsActive == true && samplingConfig.StopSequences is not { Count: > 0 }
            && !knowledge.Enabled && !_svc.IsDiffusionModel && StructuredOutputValidator.AllowsOnlyObjects(format);

    /// <summary>
    /// Whether the <c>json_schema</c> reply that was streamed is a document of its schema. A grammar does not hold a reply to
    /// everything it is checked for (it lets one of a recursive schema nest without end), and an engine that failed ends a document
    /// anywhere. Such a reply is ended with an error in place of its finish reason, which would call it complete; a collected one is
    /// answered with the same error as HTTP 422.
    /// </summary>
    private async Task<bool> EndsAsItsSchemaAsync(HttpContext ctx, StructuredOutputFormat format, string document)
    {
        var result = StructuredOutputValidator.NormalizeOutput(document, format);
        if (result.IsValid)
            return true;
        _loggerFactory.CreateLogger("TensorSharp.Server.OpenAI.StructuredOutput")
            .LogWarning("A streamed json_schema reply of {Characters} characters is not a document of its schema and ends with an error: {Reason}",
                document.Length, result.ErrorMessage);
        await SseWriter.WriteEventAsync(ctx.Response, InvalidResponse(result), ctx.RequestAborted).ConfigureAwait(false);
        await SseWriter.WriteDoneSentinelAsync(ctx.Response, ctx.RequestAborted).ConfigureAwait(false);
        await ctx.Response.Body.FlushAsync(ctx.RequestAborted).ConfigureAwait(false);
        return false;
    }

    /// <summary>The error of a reply that is not what its <c>response_format</c> asks for.</summary>
    private static object InvalidResponse(StructuredOutputNormalizationResult result)
        => new { error = new { message = result.ErrorMessage, type = "invalid_response_error", details = result.Errors } };

    private async Task<bool> FlushStructuredCompletionAsync(
        HttpContext ctx,
        string requestId,
        StructuredOutputFormat? responseFormat,
        string rawContent,
        bool useStreamParser,
        bool openaiThink,
        List<ToolFunction>? openaiTools,
        ChatStreamUpdate update,
        KnowledgeProtocolRequest knowledge,
        bool timingsPerToken)
    {
        if (useStreamParser)
        {
            var structParser = OutputParserFactory.Create(_svc.Architecture);
            structParser.Init(openaiThink, openaiTools);
            structParser.SetGenerationPromptSuffix(update.RawGenerationSuffix);
            var parsed = structParser.Add(rawContent, true);
            rawContent = parsed.Content ?? "";
        }

        var normalized = StructuredOutputValidator.NormalizeOutput(rawContent, responseFormat);
        if (!normalized.IsValid)
        {
            ctx.Response.StatusCode = 422;
            await ctx.Response.WriteAsJsonAsync(InvalidResponse(normalized)).ConfigureAwait(false);
            return false;
        }

        SseWriter.ApplyHeaders(ctx.Response);

        await SseWriter.WriteEventAsync(ctx.Response,
            OpenAIResponseFactory.StructuredContentChunk(requestId, _svc.LoadedModelName, knowledge.Normalize(normalized.NormalizedContent, structured: true)),
            ctx.RequestAborted).ConfigureAwait(false);

        // Structured output never reports tool_calls — response_format and tools
        // are rejected as a pair upstream. It can still be cut off by the budget
        // though, and reaching here means the truncated JSON happened to survive
        // normalization, so "length" is what tells the client to retry with more
        // room rather than trust a document that stops early.
        await SseWriter.WriteEventAsync(ctx.Response,
            OpenAIResponseFactory.WithTimings(knowledge.WithSources(OpenAIResponseFactory.EndChunk(requestId, _svc.LoadedModelName,
                FinishReasonMapper.ToOpenAIChat(update.FinishReason, hasToolCalls: false),
                update.PromptTokens, update.EvalTokens, update.KvCacheReusedTokens)),
                timingsPerToken ? update.Timings : null),
            ctx.RequestAborted).ConfigureAwait(false);

        await SseWriter.WriteDoneSentinelAsync(ctx.Response, ctx.RequestAborted).ConfigureAwait(false);
        await ctx.Response.Body.FlushAsync(ctx.RequestAborted).ConfigureAwait(false);
        return true;
    }

    // ---- Non-streaming ---------------------------------------------------

    private async Task CompleteSyncAsync(
        HttpContext ctx,
        string requestId,
        string modelName,
        List<ChatMessage> inferenceMessages,
        int maxTokens,
        SamplingConfig? samplingConfig,
        List<ToolFunction>? openaiTools,
        bool openaiThink,
        StructuredOutputFormat? responseFormat,
        SkillRequestPlan? skillPlan,
        ILogger skillLogger,
        Runtime.Grammar.IToolCallGrammar? toolGrammar,
        KnowledgeProtocolRequest knowledge,
        TextLoraAdapter? lora,
        SpokenCompletion? spoken = null)
    {
        if (!HostedModelGuard.TryEnsureHostedModelLoaded(_svc, modelName,
                _options.StartupModelPath, _options.StartupMmProjPath, _options.DefaultBackend, out string loadError))
        {
            ctx.Response.StatusCode = 404;
            await ctx.Response.WriteAsJsonAsync(new { error = new { message = loadError, type = "invalid_request_error" } }).ConfigureAwait(false);
            return;
        }

        samplingConfig = WithStructuredOutputConstraint(samplingConfig, responseFormat, openaiThink);
        samplingConfig = WithToolCallGrammar(samplingConfig, toolGrammar, openaiThink);
        // Before generation: a delayed grammar is active once its trigger has been generated.
        bool replyNeedsParser = OutputParserFactory.IsAlwaysRequired(_svc.Architecture, _svc.ChatTemplate, samplingConfig);

        var collector = new ChatStreamCollector();
        int promptTokens = 0, evalTokens = 0, kvReusedTokens = 0;
        string? pipelineFinishReason = null;

        await foreach (var update in _svc.ChatStreamWithSkillsAsync(inferenceMessages, maxTokens,
            ctx.RequestAborted, samplingConfig, openaiTools, openaiThink, skillPlan, skillLogger, lora).ConfigureAwait(false))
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
                pipelineFinishReason = update.FinishReason;
            }
        }

        string rawOutput = collector.PlainText();
        bool useParser = openaiThink || (openaiTools != null && openaiTools.Count > 0) || replyNeedsParser;
        object responseMessage;
        bool sawToolCalls = false;

        if (responseFormat != null)
        {
            // Validate the ANSWER, never the raw stream: a reasoning channel or a
            // message frame around it holds text (and braces) that are not the
            // structured output, exactly as the streaming path strips them first.
            string structuredText = useParser || collector.IsParsed
                ? collector.Resolve(_svc.Architecture, openaiThink, openaiTools,
                    FinishReasonMapper.IsTruncated(pipelineFinishReason)).Content ?? ""
                : rawOutput;
            var normalized = StructuredOutputValidator.NormalizeOutput(structuredText, responseFormat);
            if (!normalized.IsValid)
            {
                ctx.Response.StatusCode = 422;
                await ctx.Response.WriteAsJsonAsync(InvalidResponse(normalized)).ConfigureAwait(false);
                return;
            }

            responseMessage = OpenAIResponseFactory.StructuredAssistantMessage(knowledge.Normalize(normalized.NormalizedContent, structured: true));
        }
        else if (useParser || collector.IsParsed)
        {
            // A reply cut short reads as its stream did (ChatStreamCollector.ParseWhole).
            var parsed = collector.Resolve(_svc.Architecture, openaiThink, openaiTools,
                FinishReasonMapper.IsTruncated(pipelineFinishReason));

            // Whatever the parser separated as reasoning goes out as reasoning, as the stream
            // sends it, with thinking off too: a model that reasons although the prompt closed
            // the block (LFM3, Nemotron-H Reasoning-128K) often states its result there, and
            // a reply cut by max_tokens in the answer that follows otherwise lost it entirely.
            string? thinkingOut = !string.IsNullOrEmpty(parsed.Thinking) ? parsed.Thinking : null;
            string content = knowledge.Normalize(parsed.Content);
            responseMessage = spoken != null
                ? OpenAIResponseFactory.SpokenAssistantMessage(thinkingOut, parsed.ToolCalls, await SpeakWholeAsync(spoken, content, skillLogger).ConfigureAwait(false))
                : OpenAIResponseFactory.ParsedAssistantMessage(content, thinkingOut, parsed.ToolCalls);

            sawToolCalls = parsed.ToolCalls != null && parsed.ToolCalls.Count > 0;
        }
        else
        {
            string content = knowledge.Normalize(rawOutput);
            responseMessage = spoken != null
                ? OpenAIResponseFactory.SpokenAssistantMessage(null, null, await SpeakWholeAsync(spoken, content, skillLogger).ConfigureAwait(false))
                : OpenAIResponseFactory.PlainAssistantMessage(content);
        }

        ctx.Response.ContentType = "application/json; charset=utf-8";
        await ctx.Response.WriteAsync(JsonSerializer.Serialize(
            knowledge.WithSources(OpenAIResponseFactory.Completion(requestId, _svc.LoadedModelName, responseMessage,
                FinishReasonMapper.ToOpenAIChat(pipelineFinishReason, sawToolCalls),
                promptTokens, evalTokens, kvReusedTokens)),
            JsonOptions.IgnoreNulls)).ConfigureAwait(false);
    }
}
