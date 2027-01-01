// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
#nullable enable
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Text.Encodings.Web;
using System.Text.Json;
using Microsoft.Extensions.Logging;
using TensorSharp.Server.Hosting;

namespace TensorSharp.Server.Realtime;

/// <summary>
/// OpenAI's Realtime protocol, in the shapes of its general availability, over a <see cref="RealtimeSession"/>. TensorSharp's
/// additions to a session: the text's sampling (<c>temperature</c>, <c>top_p</c>, ... as in a chat completion), and under
/// <c>audio.output</c> the conversation's <c>language</c> (a code, or "auto": the one the user speaks) and the speech's <c>temperature</c> and <c>seed</c>.
/// </summary>
internal sealed partial class OpenAIRealtimeProtocol
{
    private const string NamedFunction = "function:";

    private static readonly JsonSerializerOptions s_json = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
    private static readonly ConcurrentDictionary<string, byte> s_ignored = new();

    private readonly IRealtimeModel _model;
    private readonly Func<string, bool> _isThisModel;
    private readonly SamplingDefaults _sampling;
    private readonly ILogger _logger;

    /// <param name="isThisModel">Whether a client's name for a model is the session's.</param>
    /// <param name="sampling">The text's sampling where the client does not say.</param>
    public OpenAIRealtimeProtocol(IRealtimeModel model, Func<string, bool> isThisModel, SamplingDefaults sampling, ILogger logger)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        _isThisModel = isThisModel ?? throw new ArgumentNullException(nameof(isThisModel));
        _sampling = sampling ?? throw new ArgumentNullException(nameof(sampling));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    /// <summary>What a session begins with.</summary>
    public RealtimeSessionOptions Defaults(bool transcribes) => new()
    {
        TranscribesOnly = transcribes,
        Transcription = transcribes ? new RealtimeTranscription() : null,
        Speaks = _model.Voices.Count > 0,
        TurnDetection = new RealtimeTurnDetection { Eagerness = _model.TurnPolicy != null ? "auto" : null },
    };

    /// <summary>The messages that tell the client of <paramref name="told"/>.</summary>
    public IEnumerable<byte[]> Messages(RealtimeEvent told) => Events(told).Select(message => JsonSerializer.SerializeToUtf8Bytes(message, s_json));

    private IEnumerable<object> Events(RealtimeEvent told)
    {
        string event_id = $"event_{Guid.NewGuid():N}";
        switch (told)
        {
            case RealtimeSessionChanged e:
                yield return new { type = e.Created ? "session.created" : "session.updated", event_id, session = Session(e.SessionId, e.Options) };
                break;
            case RealtimeError e:
                yield return new { type = "error", event_id, error = new { type = e.Server ? "server_error" : "invalid_request_error", code = e.Code, message = e.Message, param = e.Param, event_id = e.ClientEventId } };
                break;
            case RealtimeSpeechStarted e:
                yield return new { type = "input_audio_buffer.speech_started", event_id, audio_start_ms = e.AudioStartMs, item_id = e.ItemId };
                break;
            case RealtimeSpeechStopped e:
                yield return new { type = "input_audio_buffer.speech_stopped", event_id, audio_end_ms = e.AudioEndMs, item_id = e.ItemId };
                break;
            case RealtimeAudioCommitted e:
                yield return new { type = "input_audio_buffer.committed", event_id, previous_item_id = e.PreviousItemId, item_id = e.ItemId };
                break;
            case RealtimeAudioCleared:
                yield return new { type = "input_audio_buffer.cleared", event_id };
                break;
            case RealtimeItemAdded e:
                yield return new { type = "conversation.item.added", event_id, previous_item_id = e.PreviousItemId, item = Item(e.Item) };
                break;
            case RealtimeItemDone e:
                yield return new { type = "conversation.item.done", event_id, previous_item_id = e.PreviousItemId, item = Item(e.Item) };
                break;
            case RealtimeItemRetrieved e:
                yield return new { type = "conversation.item.retrieved", event_id, item = Item(e.Read()) };
                break;
            case RealtimeItemDeleted e:
                yield return new { type = "conversation.item.deleted", event_id, item_id = e.ItemId };
                break;
            case RealtimeItemTruncated e:
                yield return new { type = "conversation.item.truncated", event_id, item_id = e.ItemId, content_index = 0, audio_end_ms = e.AudioEndMs };
                break;
            case RealtimeTranscriptDelta e:
                yield return new { type = "conversation.item.input_audio_transcription.delta", event_id, item_id = e.ItemId, content_index = 0, delta = e.Delta };
                break;
            case RealtimeTranscriptDone e:
                yield return new
                {
                    type = "conversation.item.input_audio_transcription.completed", event_id, item_id = e.ItemId, content_index = 0, transcript = e.Transcript,
                    // Whole seconds, as OpenAI counts them: its .NET client reads no others.
                    usage = new { type = "duration", seconds = (int)Math.Ceiling(e.AudioSeconds) },
                };
                break;
            case RealtimeTranscriptFailed e:
                yield return new
                {
                    type = "conversation.item.input_audio_transcription.failed", event_id, item_id = e.ItemId, content_index = 0,
                    error = new { type = "transcription_error", code = e.Code, message = e.Message, param = (string?)null },
                };
                break;
            case RealtimeResponseCreated e:
                yield return new { type = "response.created", event_id, response = Response(e.Response) };
                break;
            case RealtimeResponseDone e:
                yield return new { type = "response.done", event_id, response = Response(e.Response) };
                break;
            case RealtimeOutputItemAdded e:
                yield return new { type = "response.output_item.added", event_id, response_id = e.ResponseId, output_index = e.OutputIndex, item = Item(e.Item) };
                break;
            case RealtimeOutputItemDone e:
                yield return new { type = "response.output_item.done", event_id, response_id = e.ResponseId, output_index = e.OutputIndex, item = Item(e.Item) };
                break;
            case RealtimePartAdded e:
                yield return new
                {
                    type = "response.content_part.added", event_id, response_id = e.ResponseId, item_id = e.ItemId, output_index = e.OutputIndex, content_index = 0,
                    part = Part(e.Speech, ""),
                };
                break;
            case RealtimePartDone e:
                yield return new
                {
                    type = "response.content_part.done", event_id, response_id = e.ResponseId, item_id = e.ItemId, output_index = e.OutputIndex, content_index = 0,
                    part = Part(e.Speech, e.Text),
                };
                break;
            case RealtimeTextDelta e:
                yield return new
                {
                    type = e.Speech ? "response.output_audio_transcript.delta" : "response.output_text.delta", event_id, response_id = e.ResponseId, item_id = e.ItemId,
                    output_index = e.OutputIndex, content_index = 0, delta = e.Delta,
                };
                break;
            case RealtimeTextDone { Speech: true } e:
                yield return new
                {
                    type = "response.output_audio_transcript.done", event_id, response_id = e.ResponseId, item_id = e.ItemId, output_index = e.OutputIndex, content_index = 0,
                    transcript = e.Text,
                };
                break;
            case RealtimeTextDone e:
                yield return new
                {
                    type = "response.output_text.done", event_id, response_id = e.ResponseId, item_id = e.ItemId, output_index = e.OutputIndex, content_index = 0, text = e.Text,
                };
                break;
            case RealtimeAudioDelta e:
                yield return new
                {
                    type = "response.output_audio.delta", event_id, response_id = e.ResponseId, item_id = e.ItemId, output_index = e.OutputIndex, content_index = 0, delta = e.Audio,
                };
                break;
            case RealtimeAudioDone e:
                yield return new { type = "response.output_audio.done", event_id, response_id = e.ResponseId, item_id = e.ItemId, output_index = e.OutputIndex, content_index = 0 };
                break;
            case RealtimeArguments e:
                yield return new
                {
                    type = "response.function_call_arguments.delta", event_id, response_id = e.ResponseId, item_id = e.Call.Id, output_index = e.OutputIndex,
                    call_id = e.Call.CallId, delta = e.Call.Arguments,
                };
                yield return new
                {
                    type = "response.function_call_arguments.done", event_id = $"event_{Guid.NewGuid():N}", response_id = e.ResponseId, item_id = e.Call.Id, output_index = e.OutputIndex,
                    call_id = e.Call.CallId, name = e.Call.Name, arguments = e.Call.Arguments,
                };
                break;
            default:
                throw new NotSupportedException($"no message tells of {told.GetType().Name}");
        }
    }

    /// <summary>The session as it is: what the client set, and what holds where it set nothing.</summary>
    private object Session(string id, RealtimeSessionOptions options)
    {
        object input = new
        {
            format = Format(options.InputEncoding),
            transcription = options.Transcription is { } transcription ? new { model = _model.Name, language = transcription.Language, prompt = (string?)null } : null,
            noise_reduction = (object?)null,
            turn_detection = TurnDetection(options.TurnDetection),
        };
        if (options.TranscribesOnly)
            return new { type = "transcription", @object = "realtime.transcription_session", id, include = (object?)null, audio = new { input } };
        return new
        {
            type = "realtime", @object = "realtime.session", id, model = _model.Name,
            output_modalities = Modalities(options.Speaks),
            instructions = options.Instructions ?? "",
            tools = options.Tools.Select(tool => new { type = "function", name = tool.Name, description = tool.Description, parameters = Schema(tool) }).ToArray(),
            tool_choice = options.ToolChoice.StartsWith(NamedFunction, StringComparison.Ordinal) ? new { type = "function", name = options.ToolChoice[NamedFunction.Length..] } : (object)options.ToolChoice,
            parallel_tool_calls = options.CallsInParallel,
            max_output_tokens = MaxOutputTokens(options.MaxOutputTokens),
            truncation = options.ForgetsOldTurns ? "auto" : "disabled",
            reasoning = options.ReasoningInstructions is { } told ? new { instructions = told } : null, user_time = options.UserTime,
            tracing = (object?)null, prompt = (object?)null, include = (object?)null,
            audio = new { input, output = Output(options.OutputEncoding, options.Voice ?? _model.Voices.FirstOrDefault(), options) },
        };
    }

    private object? TurnDetection(RealtimeTurnDetection? detection)
    {
        if (detection == null) return null;
        if (detection.Eagerness != null)
            return new { type = "semantic_vad", eagerness = detection.Eagerness, create_response = detection.Responds, interrupt_response = detection.Interrupts };
        bool judged = detection.AsksModel && _model.TurnPolicy != null;
        return new
        {
            type = "server_vad", threshold = detection.Threshold, prefix_padding_ms = (int)RealtimeSession.PrefixOf(detection, judged).TotalMilliseconds,
            // Null where the model says when the turn is over.
            silence_duration_ms = judged ? (int?)null : (int)detection.Silence.TotalMilliseconds,
            idle_timeout_ms = (int?)null, create_response = detection.Responds, interrupt_response = detection.Interrupts,
        };
    }

    private object? Output(RealtimeAudioEncoding encoding, string? voice, RealtimeSessionOptions options) => voice == null ? null : new
    {
        format = Format(encoding), voice, speed = 1.0, language = options.FollowsUser ? UsersLanguage : options.Language, temperature = options.SpeechTemperature, seed = options.SpeechSeed,
    };

    private static object Format(RealtimeAudioEncoding encoding) => encoding switch
    {
        RealtimeAudioEncoding.MuLaw => new { type = "audio/pcmu" },
        RealtimeAudioEncoding.ALaw => new { type = "audio/pcma" },
        _ => new { type = "audio/pcm", rate = encoding.SampleRate() },
    };

    private static string[] Modalities(bool speaks) => new[] { speaks ? "audio" : "text" };

    private static object MaxOutputTokens(int? limit) => limit is int tokens and not int.MaxValue ? tokens : "inf";

    private static object Schema(ToolFunction tool)
        => string.IsNullOrWhiteSpace(tool.ParametersSchemaJson) ? new { type = "object", properties = new { } } : JsonSerializer.Deserialize<JsonElement>(tool.ParametersSchemaJson);

    private static object Part(bool speech, string text) => speech ? new { type = "audio", transcript = text } : new { type = "text", text };

    private static object Item(RealtimeItem item)
    {
        const string @object = "realtime.item";
        string status = item.Status switch { RealtimeItemStatus.InProgress => "in_progress", RealtimeItemStatus.Incomplete => "incomplete", _ => "completed" };
        return item.Kind switch
        {
            RealtimeItemKind.FunctionCall => new { id = item.Id, @object, type = "function_call", status, name = item.Name, call_id = item.CallId, arguments = item.Arguments },
            RealtimeItemKind.FunctionCallOutput => new { id = item.Id, @object, type = "function_call_output", status, call_id = item.CallId, output = item.Output },
            _ => new { id = item.Id, @object, type = "message", status, role = item.Role, content = item.Content.Select(Content).ToArray() },
        };
    }

    private static object Content(RealtimeContent content) => content.Kind switch
    {
        RealtimeContentKind.InputText => new { type = "input_text", text = content.Text },
        RealtimeContentKind.OutputText => new { type = "output_text", text = content.Text },
        RealtimeContentKind.InputImage when content.Image != null => new { type = "input_image", image_url = $"data:{content.ImageType};base64,{Convert.ToBase64String(content.Image)}" },
        RealtimeContentKind.InputImage => new { type = "input_image" },
        RealtimeContentKind kind when content.Audio != null => new { type = AudioType(kind), audio = content.Audio, transcript = content.Text },
        RealtimeContentKind kind => new { type = AudioType(kind), transcript = content.Text },
    };

    private static string AudioType(RealtimeContentKind kind) => kind == RealtimeContentKind.InputAudio ? "input_audio" : "output_audio";

    private static object Response(RealtimeResponse response) => new
    {
        @object = "realtime.response", id = response.Id,
        status = response.Status switch
        {
            RealtimeResponseStatus.InProgress => "in_progress", RealtimeResponseStatus.Completed => "completed", RealtimeResponseStatus.Cancelled => "cancelled",
            RealtimeResponseStatus.Incomplete => "incomplete", _ => "failed",
        },
        status_details = response.Status switch
        {
            RealtimeResponseStatus.Cancelled => new { type = "cancelled", reason = response.UserSpoke ? "turn_detected" : "client_cancelled" },
            RealtimeResponseStatus.Incomplete => new { type = "incomplete", reason = "max_output_tokens" },
            RealtimeResponseStatus.Failed => new { type = "failed", error = new { type = "server_error", code = "server_error", message = response.Error } },
            _ => (object?)null,
        },
        output = response.Output.Select(Item).ToArray(),
        conversation_id = response.ConversationId,
        output_modalities = Modalities(response.Speaks),
        max_output_tokens = MaxOutputTokens(response.MaxOutputTokens),
        audio = response.Speaks ? new { output = new { format = Format(response.OutputEncoding), voice = response.Voice } } : null,
        usage = response.Usage is not { } usage ? null : new
        {
            total_tokens = usage.InputTokens + usage.OutputTextTokens + usage.OutputAudioTokens,
            input_tokens = usage.InputTokens,
            output_tokens = usage.OutputTextTokens + usage.OutputAudioTokens,
            input_token_details = new { cached_tokens = usage.CachedTokens },
            output_token_details = new { text_tokens = usage.OutputTextTokens, audio_tokens = usage.OutputAudioTokens },
        },
        metadata = response.Metadata,
    };
}
